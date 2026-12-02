import React from "react";

export default function Timeline({ step, max, onChange, labels }) {
  return (
    <div style={{ position: "absolute", bottom: 20, left: 20, right: 20, background: "#000a", padding: 12, borderRadius: 8, color: "#fff" }}>
      <div>Spectral health timeline: <b>{labels[step]}</b></div>
      <input type="range" min={0} max={max} value={step} onChange={e => onChange(+e.target.value)} style={{ width: "100%" }} />
    </div>
  );
}
