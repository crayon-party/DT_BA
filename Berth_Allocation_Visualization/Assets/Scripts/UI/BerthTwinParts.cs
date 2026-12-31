using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UIElements;

/// <summary>The four priorities as sliders. Together they are always 100 %: moving one changes the others in proportion.</summary>
public class PrioritySliders
{
    private static readonly string[] NAMES = { "Shifting", "Fatigue", "Delay", "Emissions" };     // the order of /set_weights
    private static readonly string[] ICONS = { "move", "crew", "timer", "leaf" };

    private readonly VisualElement _box;
    private readonly VisualElement[] _fills = new VisualElement[4], _knobs = new VisualElement[4];
    private readonly Label[] _shares = new Label[4];
    private float[] _values = { 0.25f, 0.25f, 0.25f, 0.25f };
    private bool _on = true;

    public event Action Changed;
    public float[] Values => (float[])_values.Clone();

    public PrioritySliders(VisualElement parent)
    {
        _box = new VisualElement();
        parent.Add(_box);
        for (int k = 0; k < 4; k++)
        {
            int i = k;
            VisualElement row = Add(_box, "priority");
            var icon = new VectorIcon { icon = ICONS[i] };
            icon.AddToClassList("panel-icon");
            icon.AddToClassList("strong");
            row.Add(icon);
            row.Add(Named(new Label(NAMES[i]), "priority-name"));

            VisualElement bar = Add(row, "slider");
            Add(bar, "slider-line");
            _fills[i] = Add(bar, "slider-fill");
            _knobs[i] = Add(bar, "slider-knob");
            foreach (VisualElement part in bar.Children()) part.pickingMode = PickingMode.Ignore;
            bar.RegisterCallback<PointerDownEvent>(e =>
            {
                if (!_on) return;
                bar.CapturePointer(e.pointerId);
                Move(i, e.localPosition.x / bar.resolvedStyle.width);
                e.StopPropagation();
            });
            bar.RegisterCallback<PointerMoveEvent>(e =>
            {
                if (bar.HasPointerCapture(e.pointerId)) Move(i, e.localPosition.x / bar.resolvedStyle.width);
            });
            bar.RegisterCallback<PointerUpEvent>(e => bar.ReleasePointer(e.pointerId));

            _shares[i] = Named(new Label(), "priority-share");
            row.Add(_shares[i]);
        }
        Draw();
    }

    /// <summary>Shows other values, without calling Changed.</summary>
    public void Set(float[] values)
    {
        if (values == null || values.Length != 4) return;
        float sum = values[0] + values[1] + values[2] + values[3];
        if (sum <= 0f) return;
        for (int i = 0; i < 4; i++) _values[i] = values[i] / sum;
        Draw();
    }

    public void Enable(bool on)
    {
        _on = on;
        _box.EnableInClassList("faded", !on);
    }

    private void Move(int moved, float to)
    {
        if (float.IsNaN(to)) return;
        to = Mathf.Round(Mathf.Clamp01(to) * 100f) / 100f;
        float others = 1f - _values[moved], left = 1f - to;
        for (int i = 0; i < 4; i++)
            if (i != moved) _values[i] = others > 0.001f ? _values[i] / others * left : left / 3f;
        _values[moved] = to;
        Draw();
        Changed?.Invoke();
    }

    private void Draw()
    {
        int[] shares = Shares(_values);
        for (int i = 0; i < 4; i++)
        {
            _fills[i].style.width = Length.Percent(_values[i] * 100f);
            _knobs[i].style.left = Length.Percent(_values[i] * 100f);
            _shares[i].text = shares[i] + " %";
        }
    }

    // Whole percentages that add up to 100
    private static int[] Shares(float[] values)
    {
        var whole = new int[4];
        int sum = 0;
        for (int i = 0; i < 4; i++) sum += whole[i] = Mathf.FloorToInt(values[i] * 100f + 0.001f);
        for (; sum < 100; sum++)
        {
            int next = 0;
            for (int i = 1; i < 4; i++)
                if (values[i] * 100f - whole[i] > values[next] * 100f - whole[next]) next = i;
            whole[next]++;
        }
        return whole;
    }

    private static VisualElement Add(VisualElement parent, string style)
    {
        VisualElement part = Named(new VisualElement(), style);
        parent.Add(part);
        return part;
    }

    private static T Named<T>(T part, string style) where T : VisualElement
    {
        part.AddToClassList(style);
        return part;
    }
}

/// <summary>Buttons side by side, of which one is chosen.</summary>
public class Choice
{
    private readonly List<VisualElement> _parts = new List<VisualElement>();
    public int Index { get; private set; }
    public event Action<int> Changed;

    public Choice(VisualElement parent, string[] names, int index)
    {
        parent.AddToClassList("choice");
        for (int k = 0; k < names.Length; k++)
        {
            int i = k;
            var part = new VisualElement();
            part.AddToClassList("choice-part");
            var name = new Label(names[i]);
            name.AddToClassList("choice-name");
            part.Add(name);
            part.AddManipulator(new Clickable(() => { if (i != Index) { Set(i); Changed?.Invoke(i); } }));
            parent.Add(part);
            _parts.Add(part);
        }
        Set(index);
    }

    /// <summary>Shows another choice, without calling Changed.</summary>
    public void Set(int index)
    {
        Index = index;
        for (int i = 0; i < _parts.Count; i++) _parts[i].EnableInClassList("choice-on", i == index);
    }
}

/// <summary>One value out of a list, with an arrow on each side.</summary>
public class Picker
{
    private readonly Label _name = new Label();
    private string[] _names = Array.Empty<string>();
    public int Index { get; private set; }
    public event Action<int> Changed;

    public Picker(VisualElement parent)
    {
        parent.AddToClassList("picker");
        parent.Add(Arrow("chevron-left", -1));
        _name.AddToClassList("picker-name");
        parent.Add(_name);
        parent.Add(Arrow("chevron-right", 1));
    }

    /// <summary>Shows a list, without calling Changed.</summary>
    public void Set(string[] names, int index)
    {
        _names = names;
        Index = Mathf.Clamp(index, 0, Mathf.Max(0, names.Length - 1));
        _name.text = names.Length == 0 ? "" : names[Index];
    }

    private VisualElement Arrow(string icon, int step)
    {
        var button = new VisualElement();
        button.AddToClassList("picker-arrow");
        var shape = new VectorIcon { icon = icon };
        shape.AddToClassList("icon");
        shape.AddToClassList("strong");
        button.Add(shape);
        button.AddManipulator(new Clickable(() =>
        {
            if (_names.Length < 2) return;
            Set(_names, (Index + step + _names.Length) % _names.Length);
            Changed?.Invoke(Index);
        }));
        return button;
    }
}
