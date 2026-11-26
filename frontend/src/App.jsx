import React, { useEffect, useState } from "react";
import MapView from "./components/MapView.jsx";
import Analytics from "./components/Analytics.jsx";
import Timeline from "./components/Timeline.jsx";
import { makeMock } from "./mockData.js";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";
const LABELS = ["Week 0", "Week 1", "Week 2", "Week 3", "Week 4"];

export default function App() {
  const [step, setStep] = useState(0);
  const [data, setData] = useState(makeMock(0));

  useEffect(() => {
    if (step === 0) {
      fetch(`${API}/predict/mock`).then(r => r.json()).then(setData).catch(() => setData(makeMock(0)));
    } else setData(makeMock(step));
  }, [step]);

  return (
    <div style={{ display: "flex", height: "100vh", background: "#111", fontFamily: "sans-serif" }}>
      <div style={{ position: "relative", flex: 1 }}>
        <MapView data={data} />
        <Timeline step={step} max={LABELS.length - 1} onChange={setStep} labels={LABELS} />
      </div>
      <aside style={{ width: 320, padding: 16, background: "#1b1b1b" }}>
        <h2 style={{ color: "#6fdc8c" }}>TerraSpectra</h2>
        <Analytics data={data} />
      </aside>
    </div>
  );
}
