import React, { useEffect, useMemo, useRef, useState } from "react";
import * as d3 from "d3";
import { Alignment, DomainSubgraph, GraphLink, GraphNode, PipelineResult } from "../types";
import NodeTooltip from "./NodeTooltip";

interface GraphVisualizationProps {
  data: PipelineResult | null;
  onSelectNode: (node: GraphNode | null) => void;
}

const width = 1000;
const height = 560;

const GraphVisualization: React.FC<GraphVisualizationProps> = ({ data, onSelectNode }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const [hovered, setHovered] = useState<GraphNode | null>(null);
  const [tooltipPos, setTooltipPos] = useState<{ x: number; y: number } | null>(null);

  const graphData = useMemo(() => {
    if (!data) return { nodes: [], links: [] as GraphLink[] };

    const { domain_subgraph, features, alignments, noise_features } = data;
    const degreeMap: Record<string, number> = {};
    domain_subgraph.edges.forEach((edge) => {
      degreeMap[edge.source] = (degreeMap[edge.source] || 0) + 1;
      degreeMap[edge.target] = (degreeMap[edge.target] || 0) + 1;
    });

    const noiseIds = new Set(noise_features.map((f) => f.feature_id));

    const domainNodes: GraphNode[] = domain_subgraph.nodes.map((node) => ({
      id: node.id,
      label: node.label,
      group: "domain",
      size: 8 + (degreeMap[node.id] || 1) * 2,
      meta: {
        type: node.type,
        code: node.ontology_code ?? "n/a",
      },
    }));

    const featureNodes: GraphNode[] = features.map((feature) => ({
      id: feature.feature_id,
      label: feature.label,
      group: noiseIds.has(feature.feature_id) ? "noise" : "llm",
      size: 10 + Math.min(feature.activation_score / 250, 16),
      meta: {
        activation: feature.activation_score.toFixed(2),
        model: feature.model,
        layer: feature.layer,
      },
    }));

    const unionNodes: GraphNode[] = alignments
      .filter((a) => a.aligned)
      .map((alignment) => ({
        id: `union-${alignment.feature_id}-${alignment.kg_node_id}`,
        label: "Aligned Concept",
        group: "union",
        size: 12 + Math.min(alignment.similarity_score * 14, 18),
        meta: {
          similarity: alignment.similarity_score.toFixed(2),
        },
      }));

    const links: GraphLink[] = [];
    domain_subgraph.edges.forEach((edge) => {
      links.push({ source: edge.source, target: edge.target, kind: "domain" });
    });

    for (let i = 0; i < features.length - 1; i += 1) {
      links.push({
        source: features[i].feature_id,
        target: features[i + 1].feature_id,
        kind: "llm",
      });
    }

    alignments
      .filter((a) => a.aligned)
      .forEach((alignment) => {
        const unionId = `union-${alignment.feature_id}-${alignment.kg_node_id}`;
        links.push({ source: alignment.kg_node_id, target: unionId, kind: "alignment" });
        links.push({ source: unionId, target: alignment.feature_id, kind: "alignment" });
      });

    const allNodes = [...domainNodes, ...featureNodes, ...unionNodes];
    const nodeIds = new Set(allNodes.map((n) => n.id));
    const safeLinks = links.filter((link) => nodeIds.has(link.source) && nodeIds.has(link.target));

    return {
      nodes: allNodes,
      links: safeLinks,
    };
  }, [data]);

  useEffect(() => {
    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();
    if (!graphData.nodes.length) return;

    const g = svg.append("g");
    const zoom = d3.zoom<SVGSVGElement, unknown>().scaleExtent([0.4, 2]).on("zoom", (event) => {
      g.attr("transform", event.transform.toString());
    });
    svg.call(zoom as any);

    const link = g
      .append("g")
      .selectAll("line")
      .data(graphData.links)
      .join("line")
      .attr("stroke-width", (d) => (d.kind === "alignment" ? 1.6 : 1))
      .attr("stroke-dasharray", (d) => (d.kind === "alignment" ? "6 4" : "0"))
      .attr("stroke", (d) => {
        if (d.kind === "domain") return "#1D9E75";
        if (d.kind === "llm") return "#185FA5";
        return "#BA7517";
      })
      .attr("opacity", 0.6);

    const node = g
      .append("g")
      .selectAll("circle")
      .data(graphData.nodes)
      .join("circle")
      .attr("r", (d) => d.size)
      .attr("fill", (d) => {
        if (d.group === "domain") return "#1D9E75";
        if (d.group === "llm") return "#185FA5";
        if (d.group === "union") return "#BA7517";
        return "#B23A3A";
      })
      .attr("stroke", "rgba(255,255,255,0.2)")
      .attr("stroke-width", 1);

    const simulation = d3
      .forceSimulation(graphData.nodes as d3.SimulationNodeDatum[])
      .force(
        "link",
        d3.forceLink(graphData.links).id((d: any) => d.id).distance((d) => (d.kind === "alignment" ? 120 : 90))
      )
      .force("charge", d3.forceManyBody().strength(-150))
      .force(
        "x",
        d3
          .forceX((d: any) => {
            if (d.group === "domain") return width * 0.2;
            if (d.group === "llm" || d.group === "noise") return width * 0.8;
            return width * 0.5;
          })
          .strength(0.3)
      )
      .force("y", d3.forceY(height * 0.5).strength(0.15))
      .force("collide", d3.forceCollide().radius((d: any) => d.size + 6));

    simulation.on("tick", () => {
      link
        .attr("x1", (d: any) => d.source.x)
        .attr("y1", (d: any) => d.source.y)
        .attr("x2", (d: any) => d.target.x)
        .attr("y2", (d: any) => d.target.y);

      node.attr("cx", (d: any) => d.x).attr("cy", (d: any) => d.y);
    });

    node
      .on("mousemove", (event, d) => {
        const rect = wrapperRef.current?.getBoundingClientRect();
        if (!rect) return;
        setHovered(d as GraphNode);
        setTooltipPos({ x: event.clientX - rect.left, y: event.clientY - rect.top });
      })
      .on("mouseleave", () => {
        setHovered(null);
        setTooltipPos(null);
      })
      .on("click", (_, d) => {
        onSelectNode(d as GraphNode);
      });

    return () => {
      simulation.stop();
    };
  }, [graphData, onSelectNode]);

  return (
    <div ref={wrapperRef} className="relative panel rounded-3xl p-4 h-[620px]">
      <svg ref={svgRef} width="100%" height="100%" viewBox={`0 0 ${width} ${height}`} />
      <NodeTooltip node={hovered} position={tooltipPos} />
    </div>
  );
};

export default GraphVisualization;
