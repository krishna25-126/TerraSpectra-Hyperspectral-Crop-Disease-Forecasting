import React from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";

export default function Analytics({ data }) {
  const bins = Array.from({ length: 5 }, (_, i) => ({
    range: `${i * 20}-${i * 20 + 20}%`,
    cells: data.cells.filter(c => c.risk >= i / 5 && (i === 4 ? c.risk <= 1 : c.risk < (i + 1) / 5)).length
  }));
  return (
    <div style={{ color: "#eee" }}>
      <h3>Field Risk</h3>
      <p style={{ fontSize: 32, margin: 0, color: "#ff5555" }}>{data.at_risk_acres.toFixed(1)} acres</p>
      <small>predicted at risk of fungal blight</small>
      <h4>Risk distribution</h4>
      <ResponsiveContainer width="100%" height={180}>
        <BarChart data={bins}>
          <XAxis dataKey="range" tick={{ fill: "#aaa", fontSize: 10 }} /><YAxis hide /><Tooltip />
          <Bar dataKey="cells" fill="#ff7043" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
