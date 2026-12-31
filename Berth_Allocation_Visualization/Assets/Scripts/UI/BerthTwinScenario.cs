using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UIElements;

/// <summary>
/// Step 3 of the twin's screen: the Scenario tab (this run, priorities, weather event) and the New scenario window.
/// Its requests go to server.py through BerthController; the weather app is reached through the server.
/// </summary>
public class BerthTwinScenario
{
    [Serializable] private class Kind { public string scenario, name; public float strength; public int first, last; }
    [Serializable] private class Site { public string site; public Kind[] kinds; }
    [Serializable] private class Last { public string site, scenario, start; public float strength; public int year; }
    [Serializable] private class Options { public Site[] sites; public Last last; }
    [Serializable] private class YearStorm { public string storm, closest, start; public int max_level; }
    [Serializable] private class YearStorms { public YearStorm[] storms; }

    private static readonly string[] MODES = { "RL", "CMOS", "FCFS" };
    private static readonly string[] TYPES = { "Destroyer", "Frigate", "Landing ship", "Patrol" };      // K, F, L, P
    private static readonly int[] FLEET = { 3, 5, 4, 12 };          // as in the MICAI paper
    private const int MOST_HOURS = 336, MOST_SHIPS = 40;
    private const string NOT_YET = "Not available yet";

    private readonly VisualElement _root;
    private readonly BerthController _twin;
    private readonly Action<string> _say;

    // Tab
    private readonly Label _run, _priorityNote, _eventTitle;
    private readonly PrioritySliders _priorities;
    private readonly VisualElement _apply, _event, _eventList;
    private readonly ScrollView _body;
    private readonly Choice _level;
    private readonly TextField _hours;
    private string _session = "", _priorityMode;
    private int _eventTick = -1;                                    // the half hour of the event that waits for Undo or Keep
    private bool _goOn, _busy;

    // Window
    private readonly VisualElement _window, _feed, _feedClosed, _feedFields, _storms, _start;
    private readonly TextField _horizon, _seed, _year, _date;
    private readonly TextField[] _ships = new TextField[4];
    private readonly Choice _mode, _weather;
    private readonly Picker _site, _kind;
    private readonly PrioritySliders _first;
    private readonly Label _firstNote, _windowNote, _feedNote, _feedProblem, _feedHelp, _yearLabel;
    private Site[] _sites = Array.Empty<Site>();
    private bool _asking;                                           // the sites are on their way
    private int _asked;                                             // only the newest answer about storms counts

    public BerthTwinScenario(VisualElement root, BerthController twin, Action<string> say)
    {
        _root = root;
        _twin = twin;
        _say = say;

        // The tab
        _body = root.Q<ScrollView>("scenario-scroll");
        VisualElement body = root.Q("scenario-body");
        var arrow = root.Q<VectorIcon>("scenario-arrow");
        Click("scenario-head", () =>
        {
            bool open = body.ClassListContains("hidden");
            body.EnableInClassList("hidden", !open);
            arrow.icon = open ? "chevron-up" : "chevron-down";
        });
        _run = root.Q<Label>("run-text");
        Click("new-scenario", Open);

        _priorities = new PrioritySliders(root.Q("priorities"));
        _priorityNote = root.Q<Label>("priority-note");
        _apply = root.Q("apply-priorities");
        _priorities.Changed += () => _apply.EnableInClassList("button-main", true);
        Click("apply-priorities", ApplyPriorities);

        _level = new Choice(root.Q("event-level"), new[] { "Clear", "Light", "Moderate", "Storm" }, 3);
        _hours = Field("event-hours", "8");
        Click("reschedule", Reschedule);
        _event = root.Q("event-result");
        _eventTitle = root.Q<Label>("event-title");
        _eventList = root.Q("event-list");
        Click("event-undo", () => Decide(false));
        Click("event-keep", () => Decide(true));

        // The window
        _window = root.Q("new-window");
        Click("new-close", Close);
        Click("new-cancel", Close);
        Click("change-port", () => _windowNote.text = NOT_YET);
        Click("upload-csv", () => _windowNote.text = NOT_YET);
        VisualElement ships = root.Q("new-ships");
        for (int i = 0; i < 4; i++)
        {
            VisualElement box = Part(ships, "field-box");
            box.Add(Text(TYPES[i], "small"));
            _ships[i] = new TextField { value = FLEET[i].ToString() };
            _ships[i].AddToClassList("field");
            box.Add(_ships[i]);
        }
        _horizon = Field("new-horizon", "168");
        _seed = Field("new-seed", "42");
        _mode = new Choice(root.Q("new-mode"), MODES, 0);
        _mode.Changed += _ => ShowFirst();
        _first = new PrioritySliders(root.Q("new-priorities"));
        _firstNote = root.Q<Label>("new-priority-note");
        _windowNote = root.Q<Label>("new-note");

        _weather = new Choice(root.Q("new-weather"), new[] { "Random", "Weather feed" }, 0);
        _weather.Changed += i => { if (i == 1) AskSites(); ShowFeed(); };
        _feed = root.Q("feed");
        _feedClosed = root.Q("feed-closed");
        _feedFields = root.Q("feed-fields");
        _feedProblem = root.Q<Label>("feed-problem");
        _feedHelp = root.Q<Label>("feed-help");
        Click("feed-again", AskSites);
        _feedNote = root.Q<Label>("feed-note");
        _storms = root.Q("feed-storms");
        _yearLabel = root.Q<Label>("feed-year-label");
        _site = new Picker(root.Q("feed-site"));
        _site.Changed += _ => ShowKinds(0);
        _kind = new Picker(root.Q("feed-kind"));
        _kind.Changed += _ => ShowYear(null);
        _year = Field("feed-year", "");
        _year.isDelayed = true;                                     // tells its value after Enter, or when left
        _year.RegisterValueChangedCallback(_ => AskStorms());
        _date = Field("feed-date", "1 Jun");
        _start = root.Q("new-start");
        Click("new-start", StartRun);
    }

    // =========================================================================
    // Every half hour of the port
    // =========================================================================

    public void Show(SimSnapshot s)
    {
        string days = (s.horizon_h / 24f).ToString("0.#", CultureInfo.InvariantCulture);
        _run.text = $"{s.vessels.Length} vessels | {days} days | Seed {s.seed} | {s.mode}";
        if (s.session_id != _session)
        {
            _session = s.session_id;
            HideEvent();
            _goOn = false;
            _priorities.Set(s.weights);
            _apply.EnableInClassList("button-main", false);
        }
        if (_priorityMode != s.mode)
        {
            _priorityMode = s.mode;
            _priorityNote.text = PriorityNote(s.mode, "Changes this run");
            _priorities.Enable(s.mode == "CMOS");
            _apply.EnableInClassList("faded", s.mode != "CMOS");
        }
        if (_eventTick >= 0 && s.tick > _eventTick)                 // the run went on: the event is kept
        {
            HideEvent();
            _goOn = false;
        }
        if (_windowOpen && s.feed && _weather.Index == 1 && _sites.Length == 0) AskSites();   // the app has been opened
        if (_windowOpen) _ends.text = $"Starting ends the current run at {BerthTwinUI.Clock(s.tick).Replace(" |", "")}";
    }

    private static string PriorityNote(string mode, string otherwise) =>
        mode == "RL" ? "This agent doesn't use priorities yet" : mode == "FCFS" ? "FCFS doesn't use priorities" : otherwise;

    // =========================================================================
    // Priorities and weather event
    // =========================================================================

    private void ApplyPriorities()
    {
        if (_twin.CurrentState == null || _priorityMode != "CMOS") { _say(PriorityNote(_priorityMode, "No run yet")); return; }
        float[] w = _priorities.Values;
        _twin.StartCoroutine(_twin.SetWeights(w[0], w[1], w[2], w[3], ok =>
        {
            _say(ok ? "Priorities applied to this run" : "The server did not take the priorities");
            if (ok) _apply.EnableInClassList("button-main", false);
        }));
    }

    private void Reschedule()
    {
        if (_busy || _twin.CurrentState == null) return;
        if (_twin.CurrentState.finished) { _say("This run is finished"); return; }
        if (!Number(_hours, 1, MOST_HOURS, out int hours)) { _say($"Lasts: type 1 to {MOST_HOURS} hours"); return; }

        _busy = true;
        _goOn = _goOn || _twin.IsStepping;                          // a second event before Undo or Keep: still go on afterwards
        _twin.OnPauseButtonClick();
        string body = $"{{\"session_id\":\"{_twin.SessionId}\",\"level\":{_level.Index},\"duration_h\":{hours}}}";
        _twin.StartCoroutine(_twin.Ask("/set_weather_event", body, (ok, answer) =>
        {
            _busy = false;
            if (!ok) { _say(answer); GoOn(); return; }
            var result = JsonUtility.FromJson<RescheduleResult>(answer);
            _twin.TakeState(result.state);
            ShowEvent(result.affected ?? Array.Empty<AffectedVessel>(), result.state.tick);
        }));
    }

    private void ShowEvent(AffectedVessel[] ships, int tick)
    {
        _eventTick = tick;
        _eventTitle.text = ships.Length == 0 ? "No vessel is held" : ships.Length == 1 ? "1 vessel is held" : $"{ships.Length} vessels are held";
        _eventList.Clear();
        foreach (AffectedVessel v in ships.OrderBy(v => v.from))
        {
            VisualElement row = Part(_eventList, "vessel-row");
            VisualElement chip = Part(row, "chip");
            chip.AddToClassList("chip-" + v.type.ToLowerInvariant());
            chip.Add(Text(BerthTwinUI.ShortName(v.id), "chip-name"));
            VisualElement text = Part(row, "vessel-text");
            bool comes = v.action == "arrival_delayed";
            text.Add(Text($"{(comes ? "In" : "Out")} after {When(v.to)}", "row-title"));
            text.Add(Text($"Was {When(v.from)}", "small"));
        }
        _event.RemoveFromClassList("hidden");
        _event.schedule.Execute(() => _body.ScrollTo(_eventTitle)).StartingIn(60);
    }

    private void Decide(bool keep)
    {
        if (_busy || _eventTick < 0) return;
        if (keep) { HideEvent(); GoOn(); return; }
        _busy = true;
        _twin.OnPauseButtonClick();
        _twin.StartCoroutine(_twin.Ask("/undo_weather_event", $"{{\"session_id\":\"{_twin.SessionId}\"}}", (ok, answer) =>
        {
            _busy = false;
            HideEvent();
            if (ok) _twin.TakeState(JsonUtility.FromJson<StepResponse>(answer).state);
            else _say(answer);
            GoOn();
        }));
    }

    private void HideEvent()
    {
        _eventTick = -1;
        _event.AddToClassList("hidden");
    }

    private void GoOn()
    {
        if (_goOn) _twin.OnPlayButtonClick();
        _goOn = false;
    }

    private static string When(float hours)
    {
        int tick = Mathf.RoundToInt(hours * 2f);
        return $"D{tick / 48 + 1} {tick / 2 % 24:00}:{tick % 2 * 30:00}";
    }

    // =========================================================================
    // New scenario
    // =========================================================================

    private bool _windowOpen;
    private Label _ends;

    private void Open()
    {
        _ends = _root.Q<Label>("new-ends");
        SimSnapshot now = _twin.CurrentState;
        if (now != null && now.horizon_h > 0)                       // start from the run that is on the screen
        {
            _horizon.value = now.horizon_h.ToString();
            _seed.value = now.seed.ToString();
            _mode.Set(Mathf.Max(0, Array.IndexOf(MODES, now.mode)));
            string codes = "KFLP";
            for (int i = 0; i < 4; i++) _ships[i].value = now.vessels.Count(v => v.type == codes[i].ToString()).ToString();
            _first.Set(now.weights);
            bool feed = now.weather != null && !string.IsNullOrEmpty(now.weather.site);
            _weather.Set(feed ? 1 : 0);
            if (feed) AskSites();
        }
        _windowNote.text = "";
        _windowOpen = true;
        ShowFirst();
        ShowFeed();
        _window.RemoveFromClassList("hidden");
        if (now != null) Show(now);
        else _ends.text = "";
    }

    private void Close()
    {
        _windowOpen = false;
        _window.AddToClassList("hidden");
    }

    private void ShowFirst()
    {
        string mode = MODES[_mode.Index];
        _first.Enable(mode == "CMOS");
        _firstNote.text = PriorityNote(mode, "Can be changed during the run");
    }

    private void ShowFeed() => _feed.EnableInClassList("hidden", _weather.Index == 0);

    private void AskSites()
    {
        if (_asking) return;
        _asking = true;
        if (_sites.Length == 0) ShowClosed("Asking the weather app", "");
        _twin.StartCoroutine(_twin.Ask("/weather/options", null, (ok, answer) =>
        {
            _asking = false;
            Options options = ok ? JsonUtility.FromJson<Options>(answer) : null;
            _sites = options?.sites ?? Array.Empty<Site>();
            if (!ok) { ShowClosed(answer, "Open the app and press Try again, or choose Random"); return; }
            if (_sites.Length == 0) { ShowClosed("The weather app has no sites yet", "Add one in the app, or choose Random"); return; }
            ShowClosed(null, "");
            _site.Set(_sites.Select(s => "Site " + s.site).ToArray(), 0);

            Last last = options.last;                               // start from the week that was sent last
            int site = last == null || string.IsNullOrEmpty(last.site) ? -1 : Array.FindIndex(_sites, s => s.site == last.site);
            if (site < 0) { ShowKinds(0); return; }
            _site.Set(_sites.Select(s => "Site " + s.site).ToArray(), site);
            int kind = Array.FindIndex(_sites[site].kinds, k => k.scenario == last.scenario && Mathf.Abs(k.strength - last.strength) < 0.001f);
            if (kind >= 0) _date.value = ShowDate(last.start);
            ShowKinds(Mathf.Max(0, kind), kind >= 0 ? last.year : (int?)null);
        }, 30));
    }

    // Without the app there is nothing to choose: a message takes the place of the fields
    private void ShowClosed(string problem, string help)
    {
        _feedProblem.text = problem ?? "";
        _feedHelp.text = help;
        _feedHelp.EnableInClassList("hidden", help == "");
        _feedClosed.EnableInClassList("hidden", problem == null);
        _feedFields.EnableInClassList("hidden", problem != null);
    }

    private Kind Chosen => _sites.Length == 0 ? null : _sites[_site.Index].kinds[_kind.Index];

    private void ShowKinds(int kind, int? year = null)
    {
        _kind.Set(_sites[_site.Index].kinds.Select(k => k.name).ToArray(), kind);
        ShowYear(year);
    }

    private void ShowYear(int? year)
    {
        Kind kind = Chosen;
        if (kind == null) return;
        _yearLabel.text = $"Year ({kind.first} to {kind.last})";
        int now = year ?? (int.TryParse(_year.value, out int typed) ? typed : kind.last);
        _year.SetValueWithoutNotify((now < kind.first || now > kind.last ? kind.last : now).ToString());
        AskStorms();
    }

    // The typhoons of the chosen year as buttons: one click sets the start date
    private void AskStorms()
    {
        Kind kind = Chosen;
        _storms.Clear();
        if (kind == null) return;
        if (!Number(_year, kind.first, kind.last, out int year)) { _feedNote.text = $"Year: type {kind.first} to {kind.last}"; return; }
        _feedNote.text = "";
        int asked = ++_asked;
        string path = $"/weather/storms?site={UnityWebRequest.EscapeURL(_sites[_site.Index].site)}&scenario={UnityWebRequest.EscapeURL(kind.scenario)}" +
                      $"&strength={kind.strength.ToString(CultureInfo.InvariantCulture)}&year={year}";
        _twin.StartCoroutine(_twin.Ask(path, null, (ok, answer) =>
        {
            if (asked != _asked) return;
            if (!ok) { _feedNote.text = answer; return; }
            YearStorm[] storms = JsonUtility.FromJson<YearStorms>(answer).storms ?? Array.Empty<YearStorm>();
            _feedNote.text = storms.Length == 0 ? "No typhoon in this year" : "Typhoons this year (click to start 2 days before)";
            foreach (YearStorm storm in storms)
            {
                VisualElement button = Part(_storms, "storm-button");
                button.Add(Text($"{storm.storm} | {ShowDate(storm.closest)} | Level {storm.max_level}", "storm-name"));
                string start = storm.start;
                button.AddManipulator(new Clickable(() => _date.value = ShowDate(start)));
            }
        }, 30));
    }

    private void StartRun()
    {
        if (_busy) return;
        if (!Number(_horizon, 24, MOST_HOURS, out int hours)) { _windowNote.text = $"Horizon: type 24 to {MOST_HOURS} hours"; return; }
        if (!Number(_seed, 0, 999999, out int seed)) { _windowNote.text = "Seed: type a number from 0 to 999999"; return; }
        var ships = new int[4];
        for (int i = 0; i < 4; i++)
            if (!Number(_ships[i], 0, MOST_SHIPS, out ships[i])) { _windowNote.text = $"{TYPES[i]}: type 0 to {MOST_SHIPS}"; return; }
        if (ships.Sum() == 0) { _windowNote.text = "Add at least one vessel"; return; }

        string more = $"\"weights\":[{string.Join(",", _first.Values.Select(v => v.ToString("0.####", CultureInfo.InvariantCulture)))}]";
        if (_weather.Index == 0) more += ",\"weather\":\"random\"";
        else
        {
            Kind kind = Chosen;
            if (kind == null) { _windowNote.text = "Open the weather app, or choose Random"; return; }
            if (!Number(_year, kind.first, kind.last, out int year)) { _windowNote.text = $"Year: type {kind.first} to {kind.last}"; return; }
            string date = ReadDate(_date.value);
            if (date == null) { _windowNote.text = "Start date: type a day and month, like 10 Sep"; return; }
            more += $",\"weather\":\"feed\",\"weather_pick\":{{\"site\":\"{_sites[_site.Index].site}\",\"scenario\":\"{kind.scenario}\"," +
                    $"\"strength\":{kind.strength.ToString(CultureInfo.InvariantCulture)},\"year\":{year},\"start\":\"{date}\"}}";
        }

        _busy = true;
        _start.AddToClassList("faded");
        _windowNote.text = "Starting";
        _twin.StartCoroutine(_twin.StartRun(seed, hours, MODES[_mode.Index], ships, more, problem =>
        {
            _busy = false;
            _start.RemoveFromClassList("faded");
            _windowNote.text = problem ?? "";
            if (problem == null) Close();
        }));
    }

    // =========================================================================
    // Texts and parts
    // =========================================================================

    private static readonly CultureInfo ENGLISH = CultureInfo.InvariantCulture;

    // "09-10" is shown as "10 Sep"
    private static string ShowDate(string monthDay) =>
        DateTime.TryParseExact("2001-" + monthDay, "yyyy-MM-dd", ENGLISH, DateTimeStyles.None, out DateTime d) ? d.ToString("d MMM", ENGLISH) : monthDay;

    // "10 Sep", "Sep 10", "10 September" or "09-10" becomes "09-10"; null if it is no date
    private static string ReadDate(string text) =>
        DateTime.TryParseExact("2001 " + (text ?? "").Trim(), new[] { "yyyy d MMM", "yyyy MMM d", "yyyy d MMMM", "yyyy MMMM d", "yyyy MM-dd" },
                               ENGLISH, DateTimeStyles.None, out DateTime d) ? d.ToString("MM-dd", ENGLISH) : null;

    private static bool Number(TextField field, int from, int to, out int value) =>
        int.TryParse(field.value, NumberStyles.Integer, ENGLISH, out value) && value >= from && value <= to;

    private TextField Field(string name, string value)
    {
        var field = _root.Q<TextField>(name);
        field.SetValueWithoutNotify(value);
        return field;
    }

    private void Click(string part, Action action) => _root.Q(part).AddManipulator(new Clickable(action));

    private static VisualElement Part(VisualElement parent, string style)
    {
        var part = new VisualElement();
        part.AddToClassList(style);
        parent.Add(part);
        return part;
    }

    private static Label Text(string text, string style)
    {
        var label = new Label(text);
        label.AddToClassList(style);
        return label;
    }
}
