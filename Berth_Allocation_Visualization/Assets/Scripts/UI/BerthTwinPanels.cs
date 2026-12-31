using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using UnityEngine;
using UnityEngine.UIElements;

/// <summary>
/// Step 2 of the twin's screen: Vessels, Tugs, Who can move, and the storm warning with its button in the header.
/// BerthTwinUI makes it and gives it every new state; it changes nothing in the simulation.
/// The weather ahead is one level per half hour, -1 where it is not known.
/// </summary>
public class BerthTwinPanels
{
    /// <summary>One typhoon of the week, from GET /timeline.</summary>
    [Serializable]
    public class Storm
    {
        public string storm;
        public int tick;                                            // when it is closest
        public int max_level;
        public float wind_kt, hs_m;                                 // the strongest around that time
    }

    private class ShipType
    {
        public string Code, Name;
        public int Limit;                                           // the highest weather level it still moves in
        public string[] Piers;                                      // where it may berth
        public ShipType(string code, string name, int limit, params string[] piers) { Code = code; Name = name; Limit = limit; Piers = piers; }
    }

    private class Row
    {
        public VisualElement Box, Chip;
        public Label Code, Title, Detail;
    }

    // Limits and piers as in naval_berth_env.py (VESSEL_SPECS), the most limited first
    private static readonly ShipType[] TYPES =
    {
        new ShipType("P", "Patrol", 0, "P3", "P4", "P5", "P6"), new ShipType("F", "Frigate", 1, "P4", "P5", "P6"),
        new ShipType("L", "Landing ship", 1, "P1", "P2", "P7", "P8"), new ShipType("K", "Destroyer", 2, "P1", "P2", "P7", "P8"),
    };
    private const int STORM = 3;                                    // tugs stop at this level
    private const int WARN_TICKS = 96;                              // warn from 48 hours before the tugs stop

    private readonly VisualElement _root, _warning, _alert, _alertIcon;
    private readonly ScrollView _list;
    private readonly Label _vesselsNow, _tugsNow, _warningTitle, _warningDetail, _alertText;
    private readonly List<Row> _rows = new List<Row>();
    private readonly List<VisualElement> _tugs = new List<VisualElement>();
    private readonly List<Label[]> _who = new List<Label[]>();
    private string _closedWarning = "";                             // the storm whose warning was closed with the button
    private string _storm = "";
    private int _stormFrom, _stormTo;

    /// <summary>Asked to show the storm on the timeline: from and to, in half hours.</summary>
    public event Action<int, int> ShowStorm;

    public BerthTwinPanels(VisualElement root)
    {
        _root = root;
        _list = root.Q<ScrollView>("vessel-list");
        _vesselsNow = root.Q<Label>("vessels-now");
        _tugsNow = root.Q<Label>("tugs-now");
        _warning = root.Q("warning");
        _warningTitle = root.Q<Label>("warning-title");
        _warningDetail = root.Q<Label>("warning-detail");
        _alert = root.Q("alert");
        _alertIcon = root.Q("alert-icon");
        _alertText = root.Q<Label>("alert-text");

        foreach (string panel in new[] { "vessels", "tugs", "who" }) CanOpen(panel);
        _alert.AddManipulator(new Clickable(() =>
        {
            if (_storm == "") return;
            _closedWarning = _closedWarning == _storm ? "" : _storm;
            ShowWarning();
        }));
        root.Q("warning-show").AddManipulator(new Clickable(() => ShowStorm?.Invoke(_stormFrom, _stormTo)));

        VisualElement who = root.Q("who-list");
        foreach (ShipType type in TYPES)
        {
            var row = Box(who, "who-row");
            Label name = Text(row, "who-name", type.Name);
            VisualElement when = Box(row, "who-when");
            _who.Add(new[] { name, Text(when, "who-until", ""), Text(when, "who-back", "") });
        }
        ShowWarning();
    }

    private void CanOpen(string panel)
    {
        VisualElement body = _root.Q(panel + "-body");
        var arrow = _root.Q<VectorIcon>(panel + "-arrow");
        _root.Q(panel + "-head").AddManipulator(new Clickable(() =>
        {
            bool open = body.ClassListContains("hidden");
            body.EnableInClassList("hidden", !open);
            arrow.icon = open ? "chevron-up" : "chevron-down";
        }));
    }

    // =========================================================================
    // Every half hour of the port
    // =========================================================================

    public void Show(SimSnapshot s, int[] weather, Storm[] storms)
    {
        ShowVessels(s, weather);
        ShowTugs(s);
        ShowWho(s, weather);
        FindStorm(s, weather, storms);
    }

    // Waiting ships first, then the ones to come, then the ones at a berth in the order they leave
    private void ShowVessels(SimSnapshot s, int[] weather)
    {
        VesselStatus[] waiting = s.vessels.Where(v => v.status == "queued" && v.due_tick < s.tick).OrderBy(v => v.due_tick).ToArray();
        VesselStatus[] coming = s.vessels.Where(v => v.status == "queued" && v.due_tick >= s.tick).OrderBy(v => v.due_tick).ToArray();
        VesselStatus[] berthed = s.vessels.Where(v => v.status == "berthed").OrderBy(v => v.dep_tick).ToArray();
        _vesselsNow.text = $"{waiting.Length} waiting";

        int n = 0;
        foreach (VesselStatus v in waiting)
            Fill(n++, v, $"Waiting {Hours(s.tick - v.due_tick)}", WhyWaiting(s, v));
        foreach (VesselStatus v in coming)
        {
            bool rough = v.due_tick < weather.Length && weather[v.due_tick] > Limit(v.type);
            Fill(n++, v, $"Due {When(v.due_tick, s.tick)}", rough ? "Too rough at that time" : $"{TypeName(v.type)} | Stays {v.stay_h} h");
        }
        foreach (VesselStatus v in berthed)
        {
            string leaves = v.dep_tick > s.tick ? $"Leaves {When(v.dep_tick, s.tick)}"
                          : s.weather_level > Limit(v.type) ? "Held by the weather" : "Leaves as soon as it can";
            Fill(n++, v, Berth(s, v), leaves);
        }
        for (int i = 0; i < _rows.Count; i++) _rows[i].Box.EnableInClassList("hidden", i >= n);
    }

    private static string WhyWaiting(SimSnapshot s, VesselStatus v)
    {
        if (s.weather_level >= STORM) return "Tugs stopped by the storm";
        if (s.weather_level > Limit(v.type)) return $"Too rough for a {TypeName(v.type).ToLowerInvariant()}";
        if (s.tugs != null && s.tugs.Length > 0 && s.tugs.All(t => t == 0)) return "All tugs are busy";
        ShipType type = Find(v.type);
        bool free = type != null && s.berths.Any(b => !b.occupied && type.Piers.Contains(b.pier));
        return free ? "Held by the scheduler" : "No free berth";
    }

    private void Fill(int i, VesselStatus v, string title, string detail)
    {
        if (i == _rows.Count)
        {
            var row = new Row { Box = Box(_list, "vessel-row") };
            row.Chip = Box(row.Box, "chip");
            row.Code = Text(row.Chip, "chip-name", "");
            VisualElement text = Box(row.Box, "vessel-text");
            row.Title = Text(text, "row-title", "");
            row.Detail = Text(text, "small", "");
            _rows.Add(row);
        }
        Row r = _rows[i];
        r.Code.text = BerthTwinUI.ShortName(v.id);
        r.Title.text = title;
        r.Detail.text = detail;
        foreach (ShipType t in TYPES) r.Chip.EnableInClassList("chip-" + t.Code.ToLowerInvariant(), t.Code == v.type);
    }

    private void ShowTugs(SimSnapshot s)
    {
        int[] tugs = s.tugs ?? Array.Empty<int>();
        VisualElement list = _root.Q("tug-list");
        while (_tugs.Count < tugs.Length)
        {
            VisualElement tug = Box(list, "tug");
            tug.Add(new VectorIcon { icon = "tug" });
            tug[0].AddToClassList("tug-icon");
            Text(tug, "tug-name", (_tugs.Count + 1).ToString());
            _tugs.Add(tug);
        }
        for (int i = 0; i < _tugs.Count; i++) _tugs[i].EnableInClassList("tug-busy", i >= tugs.Length || tugs[i] == 0);
        _tugsNow.text = s.weather_level >= STORM ? "Stopped by the storm" : $"{tugs.Count(t => t == 1)} of {tugs.Length} ready";
    }

    // =========================================================================
    // Who can move
    // =========================================================================

    private void ShowWho(SimSnapshot s, int[] weather)
    {
        for (int i = 0; i < TYPES.Length; i++)
        {
            int limit = TYPES[i].Limit;
            bool moves = s.weather_level <= limit;

            int change = Next(weather, s.tick, limit, !moves);      // when it stops, or can move again
            string until, back;
            if (!moves)
            {
                until = "Stopped now";
                back = change >= 0 ? "Back " + When(change, s.tick, true) : change == NOT_KNOWN ? "Back: not known" : "Not back this week";
            }
            else if (change >= 0)
            {
                until = "Until " + When(change, s.tick, true);
                int again = Next(weather, change, limit, true);
                back = again >= 0 ? "Back " + When(again, s.tick, true) : again == NOT_KNOWN ? "Back: not known" : "Not back this week";
            }
            else
            {
                until = change == NOT_KNOWN ? "Can move now" : "Can move all week";
                back = "";
            }
            _who[i][1].text = until;
            _who[i][2].text = back;
            _who[i][2].EnableInClassList("hidden", back == "");
            _who[i][1].EnableInClassList("who-stopped", !moves);
        }
    }

    private const int NEVER = -1, NOT_KNOWN = -2;

    // The first half hour from "tick" on where ships with this limit can (or cannot) move
    private static int Next(int[] weather, int tick, int limit, bool canMove)
    {
        for (int i = Mathf.Max(0, tick); i < weather.Length; i++)
        {
            if (weather[i] < 0) return NOT_KNOWN;
            if (weather[i] <= limit == canMove) return i;
        }
        return weather.Length == 0 ? NOT_KNOWN : NEVER;
    }

    // =========================================================================
    // The storm warning
    // =========================================================================

    private void FindStorm(SimSnapshot s, int[] weather, Storm[] storms)
    {
        string before = _storm;
        _storm = "";
        bool now = s.weather_level >= STORM;
        int from = now ? s.tick : Array.FindIndex(weather, Mathf.Min(s.tick, weather.Length), l => l >= STORM);
        if (from >= 0 && from - s.tick <= WARN_TICKS)
        {
            int to = from;
            while (to < weather.Length && weather[to] >= STORM) to++;
            while (from > 0 && from <= weather.Length && weather[from - 1] >= STORM) from--;   // where it started, if it is there already

            // The typhoon that belongs to it: its closest time is during the storm or less than a day away
            Storm typhoon = storms.Where(t => t.tick >= from - 48 && t.tick <= to + 48).OrderBy(t => Mathf.Abs(t.tick - (from + to) / 2)).FirstOrDefault();
            _storm = $"{s.session_id}|{from}";
            _stormFrom = from;
            _stormTo = Mathf.Max(to, from + 1);
            _warningTitle.text = typhoon == null ? (now ? "Storm now" : "Storm warning")
                               : $"Typhoon {(now ? "now" : "warning")} | Closest {Day(typhoon.tick)}";
            bool known = to > s.tick;                               // random weather: how long it lasts can be unknown
            string tugs = now ? (known ? $"Tugs stopped until {Day(to)}" : "Tugs stopped") : $"Tugs stop {Day(from)}";
            _warningDetail.text = typhoon == null || typhoon.wind_kt <= 0f ? tugs
                : $"{tugs} | Wind {Mathf.RoundToInt(typhoon.wind_kt)} kt | Waves {typhoon.hs_m.ToString("0.0", CultureInfo.InvariantCulture)} m";
        }
        if (_storm != before) ShowWarning();
    }

    private void ShowWarning()
    {
        bool any = _storm != "";
        _alertText.text = any ? "1 alert" : "No alerts";
        _alert.EnableInClassList("alert-on", any);
        _alertIcon.EnableInClassList("soft", !any);
        _alertIcon.EnableInClassList("strong", any);
        _warning.EnableInClassList("hidden", !any || _closedWarning == _storm);
    }

    // =========================================================================
    // Texts and parts
    // =========================================================================

    private static ShipType Find(string code) => TYPES.FirstOrDefault(t => t.Code == code);
    private static int Limit(string code) => Find(code)?.Limit ?? 0;
    private static string TypeName(string code) => Find(code)?.Name ?? code;

    // "P6 inner": the place next to the quay
    private static string Berth(SimSnapshot s, VesselStatus v)
    {
        BerthSlot slot = s.berths.FirstOrDefault(b => b.vessel_id == v.id);
        if (slot == null) return "At a berth";
        int places = s.berths.Count(b => b.pier == slot.pier);
        if (places < 2) return slot.pier;
        return $"{slot.pier} {(slot.layer <= 0 ? "inner" : slot.layer >= places - 1 ? "outer" : "middle")}";
    }

    private static string Hours(int ticks) => (ticks / 2f).ToString("0.#", CultureInfo.InvariantCulture) + " h";
    private static string Time(int tick) => $"{tick / 2 % 24:00}:{tick % 2 * 30:00}";
    private static string Day(int tick) => $"Day {tick / 48 + 1} {Time(tick)}";

    // "16:00" today, "D4 12:00" on another day
    private static string When(int tick, int now, bool alwaysDay = false) =>
        !alwaysDay && tick / 48 == now / 48 ? Time(tick) : $"D{tick / 48 + 1} {Time(tick)}";

    private static VisualElement Box(VisualElement parent, string style)
    {
        var box = new VisualElement();
        box.AddToClassList(style);
        parent.Add(box);
        return box;
    }

    private static Label Text(VisualElement parent, string style, string text)
    {
        var label = new Label(text);
        label.AddToClassList(style);
        parent.Add(label);
        return label;
    }
}
