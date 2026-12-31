using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using TMPro;
 
[System.Serializable]
public class PierSlots
{
    public Transform[] slots;
}
 
public class PortVisualizer : MonoBehaviour
{
    [Header("Prefabs")]
    public GameObject shipPrefabK;   // Destroyer
    public GameObject shipPrefabF;   // Frigate
    public GameObject shipPrefabL;   // Landing Ship
    public GameObject shipPrefabP;   // Patrol Vessel

    [Header("Pier References")]
    public Transform[] pierTransforms;          // P1-P8
    public PierSlots[] slotPositions;           // slotPositions[pier][layer]
 
    [Header("Prefabs")]
    public GameObject shipPrefab;
 
    [Header("Waiting Area")]
    public Transform anchorageOrigin;
    public float anchorageSpacing = 4f;
    public int anchorageColumns = 10;
 
    [Header("UI Elements")]
    public TMP_Text timeText;
    public TMP_Text weatherText;
    //public TMP_Text nightText;
    public TMP_Text lunchText;
    public TMP_Text shipsAtBerthText;
    public TMP_Text tugStatusText;
    public TMP_Text metricsText;

    [Header("Status Bar Icons")]
    public UnityEngine.UI.Image weatherIcon;
    public UnityEngine.UI.Image nightIcon;
    public UnityEngine.UI.Image lunchIcon;
   
    [Header("Sprites")]
    public Sprite weatherClear;
    public Sprite weatherLight;
    public Sprite weatherModerate;
    public Sprite weatherStorm;
    public Sprite iconDay;
    public Sprite iconNight;
    public Sprite iconWorking;
    public Sprite iconLunch;

    [Header("Screen Effects")]
    public UnityEngine.UI.Image nightTint;
    public UnityEngine.UI.Image weatherTint;
 
    private static readonly string[] WeatherNames = { "Clear", "Light", "Moderate", "Storm" };
 
    // One ShipView per physical ship
    private Dictionary<string, ShipView> ships = new Dictionary<string, ShipView>();
 
    private string GetPhysicalShipId(ShipState state) => state.id;
 
    public void ApplyState(StateMessage state)
    {
        UpdateShips(state.ships);
        UpdateGlobalUI(state);
    }
 
    private const float WAITING_GAP = 32f;      // between two ships at the anchorage
    private const float ANCHORAGE_SHIFT = -98f; // closer to the piers, so the camera can be closer too
    private int _waitingShips, _nextWaiting;

    private void UpdateShips(ShipState[] shipStates)
    {
        _waitingShips = 0;
        foreach (var state in shipStates)
            if (state.waiting) _waitingShips++;
        _nextWaiting = 0;

        foreach (var state in shipStates)
        {
            string pid = GetPhysicalShipId(state);
            if (!ships.TryGetValue(pid, out ShipView ship))
            {
                ship = CreateShip(state);
                ships[pid] = ship;
            }
            if (ship == null) continue;

            // Ships that are still to come or have left are not in the port
            bool away = state.status == "departed" || (state.status == "queued" && !state.waiting);
            if (ship.gameObject.activeSelf == away) ship.gameObject.SetActive(!away);
            if (!away) PositionShip(ship, state);
        }
    }
 
    private ShipView CreateShip(ShipState state)
    {
        // GameObject go = Instantiate(shipPrefab);
        // go.name = $"Ship_{GetPhysicalShipId(state)}";
        // go.transform.localScale = new Vector3(30f, 10f, 80f);
        // return go.GetComponent<ShipView>();
            GameObject prefab = state.type switch
        {
            "K" => shipPrefabK,
            "F" => shipPrefabF,
            "L" => shipPrefabL,
            "P" => shipPrefabP,
            _   => shipPrefabK
        };

        if (prefab == null)
        {
            Debug.LogWarning($"[PortVisualizer] No prefab assigned for type '{state.type}'");
            return null;
        }

        GameObject go = Instantiate(prefab);
        go.name = $"Ship_{state.type}_{state.id}";
        return go.GetComponent<ShipView>();
    }

    private void PositionShip(ShipView shipView, ShipState state)
    {
        shipView.SetState(state);
 
        // === AT BERTH ===
        if (!string.IsNullOrEmpty(state.pier) && state.layer >= 0)
        {
            int pierIdx = int.Parse(state.pier.Substring(1)) - 1;
            int slotIdx = state.layer;
 
            if (pierIdx >= 0 &&
                pierIdx < slotPositions.Length &&
                slotPositions[pierIdx] != null &&
                slotIdx >= 0 &&
                slotIdx < slotPositions[pierIdx].slots.Length)
            {
                Vector3 pos = slotPositions[pierIdx].slots[slotIdx].position;
                pos.y = 0.5f;
                shipView.transform.position = pos;
                shipView.transform.rotation = slotPositions[pierIdx].slots[slotIdx].rotation * Quaternion.Euler(0, 90, 0);
                return;
            }
        }
 
        // === WAITING: side by side at the anchorage ===
        if (state.waiting && anchorageOrigin != null)
        {
            float place = (_nextWaiting++ - (_waitingShips - 1) / 2f) * WAITING_GAP;
            shipView.transform.position = anchorageOrigin.position + new Vector3(ANCHORAGE_SHIFT, 0.5f, place);
            shipView.transform.rotation = anchorageOrigin.rotation * Quaternion.Euler(0, 90, 0);
            return;
        }

        // === ANCHORAGE (older recordings) ===
        if (anchorageOrigin != null)
        {
            int idHash  = Mathf.Abs(state.id.GetHashCode());
            int col     = idHash % anchorageColumns;
            int row     = (idHash / anchorageColumns) % anchorageColumns;
            Vector3 offset = new Vector3(col * anchorageSpacing, 0.5f, row * anchorageSpacing);
            shipView.transform.position = anchorageOrigin.position + offset;
            shipView.transform.rotation = anchorageOrigin.rotation * Quaternion.Euler(0, 90, 0);
        }
        else
        {
            shipView.transform.position = new Vector3(0f, 0.5f, 0f);
            shipView.transform.rotation = anchorageOrigin.rotation * Quaternion.Euler(0, 90, 0);        }
    }
 
    private TMP_Text weatherDetailText;

    // A small line under the status bar, made here because the bar has no room for it
    private void ShowWeatherDetail(string detail)
    {
        if (weatherDetailText == null)
        {
            if (string.IsNullOrEmpty(detail)) return;
            weatherDetailText = Instantiate(weatherText, weatherText.transform);
            weatherDetailText.name = "WeatherDetail";
            weatherDetailText.fontSize = 11f;
            weatherDetailText.textWrappingMode = TextWrappingModes.NoWrap;
            weatherDetailText.raycastTarget = false;
            RectTransform r = weatherDetailText.rectTransform;
            r.anchorMin = r.anchorMax = r.pivot = new Vector2(0f, 0.5f);
            r.sizeDelta = new Vector2(240f, 18f);
            r.anchoredPosition = new Vector2(0f, -30f);
            r.localScale = Vector3.one;
            r.localRotation = Quaternion.identity;
        }
        weatherDetailText.text = detail ?? "";
    }

    private void UpdateGlobalUI(StateMessage state)
    {
        // ── Time — convert hours to Day X  HH:MM ─────────────────────────────
        if (timeText != null)
        {
            int totalHours = state.time;
            int day        = (totalHours / 24) + 1;
            int hour       = totalHours % 24;
            timeText.text  = $"Day {day}  {hour:D2}:00";
        }
 
        // ── Weather ───────────────────────────────────────────────────────────
        if (weatherText != null)
        {
            string name    = WeatherNames[Mathf.Clamp(state.weather, 0, 3)];
            weatherText.text = $"Weather: {name}";
            ShowWeatherDetail(state.weather_detail);
        }
 
        // ── Night / Day ───────────────────────────────────────────────────────
        //if (nightText != null)
        //    nightText.text = state.is_night ? "Night" : "Day";
 
        // ── Lunch ─────────────────────────────────────────────────────────────
        if (lunchText != null)
            lunchText.text = state.is_lunch ? "Lunch Break" : "Working";
 
        // ── Ships at berth ────────────────────────────────────────────────────
        if (shipsAtBerthText != null && state.ships != null)
        {
            int atBerth = System.Array.FindAll(
                state.ships, s => !string.IsNullOrEmpty(s.pier) && s.layer >= 0).Length;
            shipsAtBerthText.text = $"Ships at Berth: {atBerth}";
        }
 
        // ── Tugs ──────────────────────────────────────────────────────────────
        if (tugStatusText != null && state.tugs != null)
        {
            var sb = new System.Text.StringBuilder();
            foreach (var tug in state.tugs)
                sb.AppendLine($"{tug.id}: {tug.status}");
            tugStatusText.text = sb.ToString();
        }
 
        // ── Metrics ───────────────────────────────────────────────────────────
        if (metricsText != null && state.metrics != null)
        {
            metricsText.text =
                $"Shifting: {state.metrics.shifting}\n" +
                $"Fatigue:  {state.metrics.fatigue:F1}\n" +
                $"Delay:    {state.metrics.delay:F1}h";
        }
 
        UpdateScreenEffects(state);
    }
 
    private void UpdateScreenEffects(StateMessage state)
    {
        // Night tint
        if (nightTint != null)
        {
            Color c = Color.black;
            c.a = state.is_night ? 0.4f : 0f;
            nightTint.color = c;
        }
 
        // Weather tint
        if (weatherTint != null)
        {
            float alpha = state.weather switch
            {
                0 => 0f,
                1 => 0.05f,
                2 => 0.11f,
                3 => 0.18f,
                _ => 0.2f
            };
            Color c = Color.white;
            c.a = alpha;
            weatherTint.color = c;
        }
    }
    public void ClearAllShips()
    {
        foreach (var ship in ships.Values)
            if (ship != null) Destroy(ship.gameObject);
        ships.Clear();
    }
    private void UpdateStatusIcons(StateMessage state)
    {
        if (lunchIcon != null)
            lunchIcon.sprite = state.is_lunch ? iconLunch : iconWorking; 
        if (weatherIcon != null)
        {
            weatherIcon.sprite = state.is_night ? iconNight :
                state.weather switch
                {
                    0 => weatherClear,
                    1 => weatherLight,
                    2 => weatherModerate,
                    3 => weatherStorm,
                    _ => weatherClear
                };
        }
    }
}