using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UIElements;

/// <summary>
/// The twin's screen (Figma: NBA-Prototype, page "Unity"). It starts by itself when the scene has a BerthController.
///
///   Step 1, this file: header, status bar, play controls, week timeline.
///   Step 2, BerthTwinPanels.cs: vessels, tugs, who can move, storm warning.
///   Look:   UI/BerthTwin/Resources/BerthTwin/Main.uxml and BerthTwin.uss
///   Data:   BerthController.OnStateUpdate, and GET /timeline/{session} for the week's weather
///
/// The old Canvas stays in the scene. While this runs, its bars are hidden and its operator panel opens from "Scenario".
/// To go back to the old screen, switch USE_NEW_UI to false.
/// </summary>
public class BerthTwinUI : MonoBehaviour
{
    private static readonly bool USE_NEW_UI = true;

    private const string FOLDER = "BerthTwin/";
    private const int TICKS_PER_DAY = 48;
    private const float TICKS_PER_SECOND = 2f;                      // at 1x: one hour of the port per second
    private const float HEADER = 126f, BOTTOM = 120f;               // header + status bar, timeline (USS pixels)
    private const float SMALLEST_SCALE = 0.85f;                     // keeps the text readable in a small Game view


    // What the camera shows, in scene units. The port lies flat: x goes from the land out to sea, z along the quay.
    private const float LAND = 0.25f;                               // share of the view above the quay line: less is more sea
    private const float QUAY_X = 22f;
    private const float PORT_FROM_Z = -526f, PORT_TO_Z = 571f;      // from pier 1 to pier 7
    private const float LEAST_DEPTH = 500f;                         // from the land to the waiting ships

    private static readonly string[] LEVELS = { "Level 0 | Clear", "Level 1 | Light", "Level 2 | Moderate", "Level 3 | Storm" };
    private static readonly string[] PALETTES = { "day", "dusk", "night" };
    private static readonly int[] SPEEDS = { 1, 2, 5, 10 };

    private BerthController _twin;
    private PanelSettings _panel;
    private Camera _camera;
    private Rect _cameraRect;
    private GameObject _oldPanel;

    private VisualElement _root, _track, _days, _levelBar, _moves, _now, _level, _message;
    private Label _time, _timeDetail, _levelName, _weatherDetail, _berths, _waiting, _shifting, _fatigue, _delay, _emissions, _messageText;
    private VectorIcon _timeIcon, _playIcon;
    private VisualElement _serverDot, _feedDot;

    private int _palette, _speed = 1;
    private SimSnapshot _snap;
    private string _session = "";
    private int _version = -1, _horizonTicks = 336;
    private int[] _weather = Array.Empty<int>();
    private BerthTwinPanels.Storm[] _storms = Array.Empty<BerthTwinPanels.Storm>();
    private BerthTwinPanels _panels;
    private VisualElement _mark;
    private bool _asking;
    private string _movesShown = "";
    private IVisualElementScheduledItem _hideMessage;

    // =========================================================================
    // Start
    // =========================================================================

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void Launch()
    {
        if (!USE_NEW_UI) return;
        var twin = FindFirstObjectByType<BerthController>();
        if (twin == null) return;

        var screen = Resources.Load<VisualTreeAsset>(FOLDER + "Main");
        var theme = Resources.Load<ThemeStyleSheet>(FOLDER + "BerthTheme");
        if (screen == null || theme == null)
        {
            Debug.LogError("[BerthTwinUI] Main.uxml or BerthTheme.tss is missing in Resources/BerthTwin. The old screen stays.");
            return;
        }

        var panel = ScriptableObject.CreateInstance<PanelSettings>();
        panel.name = "Berth twin panel";
        panel.themeStyleSheet = theme;
        panel.scaleMode = PanelScaleMode.ConstantPixelSize;
        panel.sortingOrder = 5;                                     // above the old Canvas (0), below its operator panel (10)

        var holder = new GameObject("Berth Twin UI");
        holder.SetActive(false);                                    // so the document starts with its settings in place
        var document = holder.AddComponent<UIDocument>();
        document.panelSettings = panel;
        document.visualTreeAsset = screen;
        var ui = holder.AddComponent<BerthTwinUI>();
        ui._twin = twin;
        ui._panel = panel;
        holder.SetActive(true);
    }

    private void Start()
    {
        VisualElement page = GetComponent<UIDocument>().rootVisualElement;
        page.pickingMode = PickingMode.Ignore;
        _root = page.Q("berth-twin");

        _time = _root.Q<Label>("time");
        _timeDetail = _root.Q<Label>("time-detail");
        _timeIcon = _root.Q<VectorIcon>("time-icon");
        _serverDot = _root.Q("server-dot");
        _feedDot = _root.Q("feed-dot");
        _level = _root.Q("level");
        _levelName = _root.Q<Label>("level-name");
        _weatherDetail = _root.Q<Label>("weather-detail");
        _berths = _root.Q<Label>("berths");
        _waiting = _root.Q<Label>("waiting");
        _shifting = _root.Q<Label>("shifting");
        _fatigue = _root.Q<Label>("fatigue");
        _delay = _root.Q<Label>("delay");
        _emissions = _root.Q<Label>("emissions");
        _playIcon = _root.Q<VectorIcon>("play-icon");
        _track = _root.Q("track");
        _days = _root.Q("days");
        _levelBar = _root.Q("levels");
        _moves = _root.Q("moves");
        _now = _root.Q("now");
        _message = _root.Q("message");
        _messageText = _root.Q<Label>("message-text");

        OnClick("menu", () => Say("The menu is not available yet"));
        OnClick("palette", NextPalette);
        OnClick("play", PlayOrPause);
        OnClick("step", StepOnce);
        OnClick("reset", () => _twin.OnResetButtonClick());
        OnClick("scenario", () => { if (_oldPanel != null) _oldPanel.SetActive(true); });
        foreach (int s in SPEEDS)
        {
            int speed = s;
            OnClick("speed-" + speed, () => SetSpeed(speed));
        }

        _track.RegisterCallback<GeometryChangedEvent>(_ => DrawTimeline());
        _panels = new BerthTwinPanels(_root);
        _panels.ShowStorm += MarkStorm;
        PutOldScreenAway();

        _twin.OnStateUpdate += Show;
        _twin.OnApiError += ServerProblem;
        if (_twin.CurrentState != null) Show(_twin.CurrentState);

        SetSpeed(_speed);
        _root.schedule.Execute(KeepUp).Every(100);
    }

    private void OnDestroy()
    {
        if (_twin != null)
        {
            _twin.OnStateUpdate -= Show;
            _twin.OnApiError -= ServerProblem;
        }
        if (_camera != null) _camera.rect = _cameraRect;
        if (_panel != null) Destroy(_panel);
    }

    private void OnClick(string part, Action action)
    {
        _root.Q(part).AddManipulator(new Clickable(action));
    }

    // Hides the old bars. The operator panel moves to a canvas above this screen, so it can still be opened.
    private void PutOldScreenAway()
    {
        GameObject old = GameObject.Find("Canvas");
        if (old != null)
        {
            Transform panel = old.transform.Find("Operator Panel");
            foreach (Transform child in old.transform)
                if (child != panel && !child.name.EndsWith("Tint"))
                    child.gameObject.SetActive(false);

            if (panel != null)
            {
                var above = new GameObject("Old operator panel", typeof(Canvas), typeof(UnityEngine.UI.CanvasScaler), typeof(UnityEngine.UI.GraphicRaycaster));
                var canvas = above.GetComponent<Canvas>();
                canvas.renderMode = RenderMode.ScreenSpaceOverlay;
                canvas.sortingOrder = 10;
                panel.SetParent(above.transform, false);
                _oldPanel = panel.gameObject;
                _oldPanel.SetActive(false);
            }
        }

        _camera = Camera.main != null ? Camera.main : FindFirstObjectByType<Camera>();
        if (_camera != null)
        {
            _cameraRect = _camera.rect;
        }
    }

    // =========================================================================
    // Ten times a second: size, camera, play button
    // =========================================================================

    private void KeepUp()
    {
        float scale = Mathf.Max(SMALLEST_SCALE, Mathf.Min(Screen.width / 1920f, Screen.height / 1080f));
        if (!Mathf.Approximately(_panel.scale, scale)) _panel.scale = scale;

        if (_camera != null && Screen.height > 0)                   // the port fills the space between the bars
        {
            float below = Mathf.Clamp01(BOTTOM * scale / Screen.height), above = Mathf.Clamp01(HEADER * scale / Screen.height);
            var free = new Rect(0f, below, 1f, Mathf.Max(0.1f, 1f - below - above));
            if (_camera.rect != free) _camera.rect = free;
            FramePort();
        }

        _playIcon.icon = _twin.IsStepping ? "pause" : "play";
    }

    // As close as possible with every berth and the waiting ships in view. The camera looks straight down, land at the top.
    private void FramePort()
    {
        float width = PORT_TO_Z - PORT_FROM_Z;
        float depth = Mathf.Max(LEAST_DEPTH, width / Mathf.Max(0.1f, _camera.aspect));
        float height = depth / 2f / Mathf.Tan(_camera.fieldOfView * 0.5f * Mathf.Deg2Rad);
        var place = new Vector3(QUAY_X + depth * (0.5f - LAND), height, (PORT_FROM_Z + PORT_TO_Z) / 2f);
        if ((_camera.transform.position - place).sqrMagnitude > 0.01f) _camera.transform.position = place;
    }

    // =========================================================================
    // Every half hour of the port
    // =========================================================================

    private void Show(SimSnapshot s)
    {
        if (s == null || s.metrics == null) return;
        _snap = s;
        if (s.horizon_h > 0) _horizonTicks = s.horizon_h * 2;
        _serverDot.EnableInClassList("dot-off", false);
        _feedDot.EnableInClassList("dot-off", false);
        _feedDot.EnableInClassList("dot-idle", !s.feed);            // the weather app is closed: not an error

        // Header
        bool night = s.tick % TICKS_PER_DAY >= 44 || s.tick % TICKS_PER_DAY <= 14;
        int left = Mathf.Max(0, _horizonTicks - s.tick) / 2;
        int tugs = s.tugs == null ? 0 : s.tugs.Count(t => t == 1);
        string tugsNow = s.weather_level >= 3 ? "Tugs stopped" : tugs == 0 ? "Tugs busy" : "Tugs working";
        _time.text = Clock(s.tick);
        _timeDetail.text = s.finished ? "Finished" : $"{(night ? "Night" : "Daytime")} | {tugsNow} | {left} h left";
        _timeIcon.icon = night ? "night" : "day";

        // Status bar
        int level = Mathf.Clamp(s.weather_level, 0, 3);
        _levelName.text = LEVELS[level];
        SetLevelClass(_level, level);
        bool fromApp = s.weather != null && !string.IsNullOrEmpty(s.weather.site);
        _weatherDetail.text = fromApp
            ? $"{(s.feed ? "" : "Saved week | ")}{Whole(s.weather.wind_kt)} kt | Gust {Whole(s.weather.gust_kt)} | Waves {s.weather.hs_m.ToString("0.0", CultureInfo.InvariantCulture)} m"
            : "Random weather";
        _berths.text = $"{s.berths.Count(b => b.occupied)} / {s.berths.Length}";
        _waiting.text = s.vessels.Count(v => v.status == "queued" && v.due_tick < s.tick).ToString();
        _shifting.text = s.metrics.shifting.ToString();
        _fatigue.text = s.metrics.fatigue.ToString("0.#", CultureInfo.InvariantCulture);
        _delay.text = s.metrics.delay.ToString("0.#", CultureInfo.InvariantCulture) + " h";
        _emissions.text = s.metrics.emissions.ToString("0.#", CultureInfo.InvariantCulture) + " t";

        // Timeline
        if (s.session_id != _session || s.weather_version != _version)
        {
            if (!_asking) StartCoroutine(AskTimeline(s.session_id, s.weather_version));
        }
        else if (s.tick > 0 && s.tick <= _weather.Length && _weather[s.tick - 1] != s.weather_level)
        {
            _weather[s.tick - 1] = s.weather_level;                 // random weather is only known once it is there
            DrawLevels();
        }
        DrawNow();
        DrawMoves();
        ShowPanels();
    }

    private void ShowPanels()
    {
        if (_snap == null) return;
        bool ready = _snap.session_id == _session;                  // a new run: its weather ahead is still being asked
        _panels.Show(_snap, ready ? _weather : Array.Empty<int>(), ready ? _storms : Array.Empty<BerthTwinPanels.Storm>());
    }

    private void ServerProblem(string problem)
    {
        _serverDot.EnableInClassList("dot-off", true);
        _feedDot.EnableInClassList("dot-off", true);
        _timeDetail.text = "The server does not answer";
    }

    [Serializable]
    private class Timeline
    {
        public int version;
        public int[] levels;                                        // -1: not known
        public BerthTwinPanels.Storm[] storms;
    }

    private IEnumerator AskTimeline(string session, int version)
    {
        _asking = true;
        using (var request = UnityWebRequest.Get($"{_twin.ServerUrl}/timeline/{session}"))
        {
            request.timeout = 5;
            yield return request.SendWebRequest();
            if (request.result == UnityWebRequest.Result.Success)
            {
                var answer = JsonUtility.FromJson<Timeline>(request.downloadHandler.text);
                _weather = answer.levels ?? Array.Empty<int>();
                _storms = answer.storms ?? Array.Empty<BerthTwinPanels.Storm>();
                _version = answer.version;
                _session = session;
                DrawTimeline();
                ShowPanels();
            }
        }
        _asking = false;
    }

    // =========================================================================
    // Timeline
    // =========================================================================

    private float Width => float.IsNaN(_track.resolvedStyle.width) ? 0f : _track.resolvedStyle.width;

    private void DrawTimeline()
    {
        DrawDays();
        DrawLevels();
        DrawNow();
        _movesShown = "";
        DrawMoves();
    }

    private void DrawDays()
    {
        _days.Clear();
        float day = Width * TICKS_PER_DAY / _horizonTicks;
        for (int d = 0; d * TICKS_PER_DAY < _horizonTicks; d++)
        {
            Place(_days, new VisualElement(), "day-line", d * day);
            if (day >= 66f || d % 2 == 0) Place(_days, new Label($"Day {d + 1}"), "day-name", d * day + 6f);
        }
    }

    private void DrawLevels()
    {
        _levelBar.Clear();
        float tick = Width / _horizonTicks;
        for (int from = 0; from < _weather.Length;)
        {
            int to = from, level = _weather[from];
            while (to < _weather.Length && _weather[to] == level) to++;

            float width = (to - from) * tick;
            var part = new VisualElement();
            SetLevelClass(part, level);
            part.style.width = width;
            Place(_levelBar, part, "segment", from * tick);

            string text = LevelText(level, width);
            if (text != "")
            {
                var name = new Label(text);
                name.AddToClassList("segment-name");
                part.Add(name);
            }
            from = to;
        }
    }

    private static string LevelText(int level, float width)
    {
        if (level < 0) return width >= 170f ? "Not known yet" : "";
        if (width >= 168f) return LEVELS[level];
        if (width >= 66f) return "Level " + level;
        return width >= 17f ? level.ToString() : "";
    }

    private void DrawNow()
    {
        if (_snap == null) return;
        _now.style.left = Mathf.Clamp(_snap.tick * Width / _horizonTicks, 0f, Mathf.Max(0f, Width - 3f));
        _now.BringToFront();
    }

    // "Show" on the storm warning: a frame around the storm that blinks and goes away
    private void MarkStorm(int from, int to)
    {
        _mark?.RemoveFromHierarchy();
        var mark = _mark = new VisualElement();
        float tick = Width / _horizonTicks;
        mark.style.width = Mathf.Max(12f, (to - from) * tick);
        Place(_track, mark, "storm-mark", from * tick);
        mark.schedule.Execute(() => mark.visible = !mark.visible).Every(350).ForDuration(2400);
        mark.schedule.Execute(() => mark.visible = true).StartingIn(2600);
        mark.schedule.Execute(() => mark.RemoveFromHierarchy()).StartingIn(5000);
    }

    // The planned arrivals and departures still to come: "F04 in", "K03 out"
    private void DrawMoves()
    {
        if (_snap == null || Width <= 0f) return;
        var plan = new SortedDictionary<int, List<string>>();
        foreach (VesselStatus v in _snap.vessels)
        {
            bool leaves = v.status == "berthed" && v.dep_tick >= _snap.tick;
            bool comes = v.status == "queued" && v.due_tick >= _snap.tick;
            int when = leaves ? v.dep_tick : v.due_tick;
            if (!(leaves || comes) || when >= _horizonTicks) continue;
            if (!plan.TryGetValue(when, out List<string> names)) plan[when] = names = new List<string>();
            names.Add(ShortName(v.id) + (leaves ? " out" : " in"));
        }

        string all = string.Join(";", plan.Select(p => p.Key + string.Join(",", p.Value)));
        if (all == _movesShown) return;
        _movesShown = all;

        _moves.Clear();
        float free = 0f;
        Label last = null;
        int hidden = 0;
        foreach (KeyValuePair<int, List<string>> p in plan)
        {
            float x = p.Key * Width / _horizonTicks;
            string text = p.Value.Count <= 2 ? string.Join(", ", p.Value) : p.Value[0];
            int more = p.Value.Count <= 2 ? 0 : p.Value.Count - 1;
            float needed = 8f + text.Length * 9f;
            if (x < free || x + needed + 34f > Width)               // no room: count it on the one before
            {
                if (last == null) continue;
                hidden += p.Value.Count;
                last.text = $"{last.userData} +{hidden}";
                continue;
            }
            Place(_moves, new VisualElement(), "move-line", x);
            last = new Label(more > 0 ? $"{text} +{more}" : text) { userData = text };
            Place(_moves, last, "move-name", x + 8f);
            hidden = more;
            free = x + needed + 42f;                                // leaves room for "+3"
        }
    }

    private static void Place(VisualElement parent, VisualElement child, string style, float left)
    {
        child.AddToClassList(style);
        child.pickingMode = PickingMode.Ignore;
        child.style.left = left;
        parent.Add(child);
    }

    private static void SetLevelClass(VisualElement part, int level)
    {
        for (int i = 0; i <= 3; i++) part.EnableInClassList("level-" + i, i == level);
        part.EnableInClassList("level-unknown", level < 0);
    }

    // =========================================================================
    // Buttons
    // =========================================================================

    private void PlayOrPause()
    {
        if (_snap != null && _snap.finished)
        {
            Say("This run is finished. Press Reset to start again");
            return;
        }
        if (_twin.IsStepping) _twin.OnPauseButtonClick();
        else _twin.OnPlayButtonClick();
        KeepUp();
    }

    private void StepOnce()
    {
        _twin.OnPauseButtonClick();
        _twin.OnStepButtonClick();
    }

    private void SetSpeed(int speed)
    {
        _speed = speed;
        float seconds = 1f / (TICKS_PER_SECOND * speed);
        _twin.playbackInterval = seconds;                           // for the next start
        _twin.StepInterval = seconds;                               // for the one running
        foreach (int s in SPEEDS) _root.Q("speed-" + s).EnableInClassList("speed-on", s == speed);
    }

    private void NextPalette()
    {
        _root.RemoveFromClassList(PALETTES[_palette]);
        _palette = (_palette + 1) % PALETTES.Length;
        _root.AddToClassList(PALETTES[_palette]);
        _root.Query<VectorIcon>().ForEach(i => i.MarkDirtyRepaint());
    }

    private void Say(string text)
    {
        _messageText.text = text;
        _message.RemoveFromClassList("hidden");
        _hideMessage?.Pause();
        _hideMessage = _message.schedule.Execute(() => _message.AddToClassList("hidden")).StartingIn(3000);
    }

    // =========================================================================
    // Texts
    // =========================================================================

    private static string Clock(int tick)
    {
        int minutes = tick * 30;
        return $"Day {minutes / 1440 + 1} | {minutes / 60 % 24:00}:{minutes % 60:00}";
    }

    private static int Whole(float value) => Mathf.RoundToInt(value);

    // "K0_12" is the first destroyer: K01
    public static string ShortName(string id)
    {
        int end = id.IndexOf('_');
        string head = end < 0 ? id : id.Substring(0, end);
        return head.Length > 1 && int.TryParse(head.Substring(1), out int n) ? $"{head[0]}{n + 1:00}" : id;
    }
}
