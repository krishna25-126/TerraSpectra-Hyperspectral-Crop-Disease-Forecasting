import React from "react";
import DeckGL from "@deck.gl/react";
import { GridCellLayer } from "@deck.gl/layers";
import { Map } from "react-map-gl/maplibre";
import "maplibre-gl/dist/maplibre-gl.css";

const VIEW = { longitude: 75.813, latitude: 26.937, zoom: 14, pitch: 55, bearing: -15 };
const STYLE = "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json";

export default function MapView({ data, threshold = 0.5 }) {
  const layer = new GridCellLayer({
    id: "risk-grid",
    data: data.cells.filter(c => c.risk > 0.05),
    getPosition: d => [d.lon, d.lat],
    cellSize: data.cell_size_deg * 111320,
    getElevation: d => d.risk * 40,
    extruded: true,
    getFillColor: d => d.risk > threshold ? [255, 40, 40, 220] : [255, 200, 0, 140],
    pickable: true,
    updateTriggers: { getFillColor: [threshold] }
  });
  return (
    <DeckGL initialViewState={VIEW} controller layers={[layer]}
      getTooltip={({ object }) => object && `Risk: ${(object.risk * 100).toFixed(0)}%`}>
      <Map mapStyle={STYLE} />
    </DeckGL>
  );
}
