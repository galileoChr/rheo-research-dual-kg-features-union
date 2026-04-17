import { Box, Button, Collapse, Paper, Switch, Typography } from "@mui/material";
import { useMemo, useState } from "react";

const palette = {
  grounded: { fill: "#E1F5EE", stroke: "#0F6E56", text: "#0F6E56" },
  partial: { fill: "#FAEEDA", stroke: "#854F0B", text: "#854F0B" },
  ungrounded: { fill: "#FCEBEB", stroke: "#A32D2D", text: "#A32D2D" },
  neutral: { fill: "#F1EFE8", stroke: "#B4B2A9", text: "#2C2C2A" },
  background: "#FAFAF7",
  card: "#FFFFFF",
  border: "rgba(0,0,0,0.08)",
  textPrimary: "#2C2C2A",
  textSecondary: "#5F5E5A",
};

const alignment = {
  pregnancy: { snomed: "SNOMED:77386006", label: "Pregnancy", aligned: true, similarity: 0.94 },
  right_upper_quadrant: { snomed: "SNOMED:301717006", label: "Right upper quadrant pain", aligned: true, similarity: 0.91 },
  headache: { snomed: "SNOMED:25064002", label: "Headache", aligned: true, similarity: 0.93 },
  high_blood_pressure: { snomed: "SNOMED:38341003", label: "Hypertensive disorder", aligned: true, similarity: 0.89 },
  liver_conditions: { snomed: "SNOMED:166603001", label: "Liver function test abnormal", aligned: true, similarity: 0.85 },
  preeclampsia: { snomed: "SNOMED:398254007", label: "Preeclampsia", aligned: true, similarity: 0.96 },
  biliary_disorders: { snomed: "SNOMED:266474003", label: "Biliary disorder", aligned: true, similarity: 0.72 },
  epigastric_pain: { snomed: "SNOMED:79922009", label: "Epigastric pain", aligned: true, similarity: 0.9 },
  edema: { snomed: "SNOMED:267038008", label: "Edema", aligned: true, similarity: 0.88 },
  hemorrhage: { snomed: "SNOMED:131148009", label: "Hemorrhage", aligned: false, similarity: 0.38 },
  visual_deficits: { snomed: "SNOMED:63102001", label: "Visual disturbance", aligned: true, similarity: 0.92 },
  protein_in_urine: { snomed: "SNOMED:29738008", label: "Proteinuria", aligned: true, similarity: 0.95 },
};

type Node = {
  id: string;
  label: string;
  level: "output" | "criteria" | "diagnosis" | "symptoms" | "input";
  x: number;
  y: number;
  width: number;
  height: number;
};

type Edge = {
  id: string;
  source: string;
  target: string;
  kind: "grounded" | "ungrounded" | "alternative";
};

const nodes: Node[] = [
  { id: "input_prompt", label: "A 32-year-old female at 30 weeks gestation presents with severe right upper quadrant pain, mild headache, and nausea. BP is 162/98 mmHg, and labs show mildly elevated liver enzymes.", level: "input", x: 140, y: 520, width: 680, height: 58 },
  { id: "pregnancy", label: "pregnancy", level: "symptoms", x: 180, y: 430, width: 120, height: 38 },
  { id: "right_upper_quadrant", label: "right upper quadrant", level: "symptoms", x: 350, y: 430, width: 140, height: 38 },
  { id: "headache", label: "headache", level: "symptoms", x: 520, y: 430, width: 110, height: 38 },
  { id: "high_blood_pressure", label: "(high) blood pressure", level: "symptoms", x: 670, y: 430, width: 160, height: 38 },
  { id: "liver_conditions", label: "liver conditions & tests", level: "symptoms", x: 850, y: 430, width: 170, height: 38 },

  { id: "preeclampsia", label: "preeclampsia", level: "diagnosis", x: 520, y: 320, width: 150, height: 44 },
  { id: "biliary_disorders", label: "biliary system disorders", level: "diagnosis", x: 820, y: 320, width: 170, height: 40 },

  { id: "epigastric_pain", label: "epigastric pain", level: "criteria", x: 260, y: 230, width: 130, height: 34 },
  { id: "edema", label: "edema", level: "criteria", x: 420, y: 230, width: 90, height: 34 },
  { id: "hemorrhage", label: "hemorrhage", level: "criteria", x: 560, y: 230, width: 110, height: 34 },
  { id: "visual_deficits", label: "visual deficits", level: "criteria", x: 720, y: 230, width: 120, height: 34 },
  { id: "protein_in_urine", label: "protein in urine", level: "criteria", x: 880, y: 230, width: 130, height: 34 },

  { id: "visual_disturbances", label: "Visual disturbances", level: "output", x: 700, y: 120, width: 150, height: 36 },
  { id: "proteinuria", label: "proteinuria", level: "output", x: 880, y: 120, width: 120, height: 36 },
];

const edges: Edge[] = [
  { id: "input-pregnancy", source: "input_prompt", target: "pregnancy", kind: "grounded" },
  { id: "input-ruq", source: "input_prompt", target: "right_upper_quadrant", kind: "grounded" },
  { id: "input-headache", source: "input_prompt", target: "headache", kind: "grounded" },
  { id: "input-bp", source: "input_prompt", target: "high_blood_pressure", kind: "grounded" },
  { id: "input-liver", source: "input_prompt", target: "liver_conditions", kind: "grounded" },

  { id: "pregnancy-preeclampsia", source: "pregnancy", target: "preeclampsia", kind: "grounded" },
  { id: "ruq-preeclampsia", source: "right_upper_quadrant", target: "preeclampsia", kind: "grounded" },
  { id: "headache-preeclampsia", source: "headache", target: "preeclampsia", kind: "grounded" },
  { id: "bp-preeclampsia", source: "high_blood_pressure", target: "preeclampsia", kind: "grounded" },
  { id: "liver-preeclampsia", source: "liver_conditions", target: "preeclampsia", kind: "grounded" },

  { id: "pregnancy-biliary", source: "pregnancy", target: "biliary_disorders", kind: "alternative" },

  { id: "preeclampsia-epigastric", source: "preeclampsia", target: "epigastric_pain", kind: "grounded" },
  { id: "preeclampsia-edema", source: "preeclampsia", target: "edema", kind: "grounded" },
  { id: "preeclampsia-hemorrhage", source: "preeclampsia", target: "hemorrhage", kind: "ungrounded" },
  { id: "preeclampsia-visual", source: "preeclampsia", target: "visual_deficits", kind: "grounded" },
  { id: "preeclampsia-protein", source: "preeclampsia", target: "protein_in_urine", kind: "grounded" },

  { id: "visual-visualout", source: "visual_deficits", target: "visual_disturbances", kind: "grounded" },
  { id: "protein-protout", source: "protein_in_urine", target: "proteinuria", kind: "grounded" },
];

const levelLabels = [
  { label: "Model output", y: 120 },
  { label: "Additional diagnostic criteria", y: 230 },
  { label: "Diagnoses", y: 320 },
  { label: "Symptoms / patient status", y: 430 },
  { label: "Input tokens", y: 520 },
];

const getGroundingColor = (id: string, groundedOn: boolean) => {
  if (!groundedOn) return palette.neutral;
  const meta = alignment[id as keyof typeof alignment];
  if (!meta) return palette.neutral;
  if (meta.similarity >= 0.75) return palette.grounded;
  if (meta.similarity >= 0.45) return palette.partial;
  return palette.ungrounded;
};

interface AttributionGraphFigureProps {
  embedded?: boolean;
}

const AttributionGraphFigure = ({ embedded = false }: AttributionGraphFigureProps) => {
  const [groundedOn, setGroundedOn] = useState(true);
  const [tooltip, setTooltip] = useState<{ node: Node; x: number; y: number } | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [showPath, setShowPath] = useState(false);

  const adjacency = useMemo(() => {
    const map: Record<string, string[]> = {};
    edges.forEach((edge) => {
      map[edge.source] = map[edge.source] || [];
      map[edge.source].push(edge.target);
      map[edge.target] = map[edge.target] || [];
      map[edge.target].push(edge.source);
    });
    return map;
  }, []);

  const highlighted = useMemo(() => {
    if (!selected) return new Set<string>();
    const visited = new Set<string>();
    const stack = [selected];
    while (stack.length) {
      const node = stack.pop()!;
      if (visited.has(node)) continue;
      visited.add(node);
      (adjacency[node] || []).forEach((n) => {
        if (!visited.has(n)) stack.push(n);
      });
    }
    return visited;
  }, [selected, adjacency]);

  const aggregateAligned = 11;
  const totalNodes = 12;
  const aggregateScore = 0.917;

  const content = (
    <>
      <Paper sx={{ p: 2, border: `1px solid ${palette.border}`, boxShadow: "none", mb: 2 }}>
        <Box display="flex" alignItems="center" justifyContent="space-between">
          <Typography variant="body2" color={palette.textSecondary}>
            Raw attribution graph
          </Typography>
          <Box display="flex" alignItems="center" gap={1}>
            <Typography variant="body2" color={palette.textSecondary}>
              With grounding annotations
            </Typography>
            <Switch checked={groundedOn} onChange={() => setGroundedOn((prev) => !prev)} />
          </Box>
        </Box>
      </Paper>

      <Paper sx={{ p: 2, border: `1px solid ${palette.border}`, boxShadow: "none", mb: 2 }}>
        <Box position="relative">
          <svg width="100%" height={620} viewBox="0 0 1100 620">
            {levelLabels.map((level) => (
              <text key={level.label} x={20} y={level.y - 12} fontSize={12} fill={palette.textSecondary}>
                {level.label}
              </text>
            ))}

            {edges.map((edge) => {
              const source = nodes.find((n) => n.id === edge.source)!;
              const target = nodes.find((n) => n.id === edge.target)!;
              const highlight = selected ? highlighted.has(edge.source) && highlighted.has(edge.target) : false;
              const stroke =
                edge.kind === "grounded"
                  ? palette.grounded.stroke
                  : edge.kind === "ungrounded"
                  ? palette.ungrounded.stroke
                  : palette.textSecondary;
              const dash = edge.kind === "grounded" ? "0" : edge.kind === "ungrounded" ? "4 4" : "5 5";

              return (
                <line
                  key={edge.id}
                  x1={source.x + source.width / 2}
                  y1={source.y}
                  x2={target.x + target.width / 2}
                  y2={target.y + target.height}
                  stroke={stroke}
                  strokeWidth={highlight ? 2 : 1.4}
                  strokeDasharray={dash}
                  opacity={highlight ? 1 : 0.6}
                />
              );
            })}

            {nodes.map((node) => {
              const colors = node.level === "input" ? palette.neutral : getGroundingColor(node.id, groundedOn);
              const isSelected = selected === node.id;
              return (
                <g
                  key={node.id}
                  onMouseMove={(event) => {
                    const rect = (event.target as SVGGraphicsElement).getBoundingClientRect();
                    setTooltip({ node, x: rect.left + rect.width / 2, y: rect.top });
                  }}
                  onMouseLeave={() => setTooltip(null)}
                  onClick={() => setSelected(node.id === selected ? null : node.id)}
                >
                  <rect
                    x={node.x}
                    y={node.y}
                    width={node.width}
                    height={node.height}
                    rx={10}
                    fill={colors.fill}
                    stroke={colors.stroke}
                    strokeWidth={isSelected ? 2.4 : 1.4}
                  />
                  <text
                    x={node.x + node.width / 2}
                    y={node.y + node.height / 2 + 4}
                    textAnchor="middle"
                    fontSize={12}
                    fill={colors.text}
                  >
                    {node.label}
                  </text>
                </g>
              );
            })}
          </svg>

          {tooltip && (
            <Box
              sx={{
                position: "fixed",
                left: tooltip.x + 12,
                top: tooltip.y - 12,
                background: "#FFFFFF",
                border: `1px solid ${palette.border}`,
                borderRadius: 2,
                p: 1.5,
                maxWidth: 260,
                zIndex: 10,
              }}
            >
              <Typography variant="subtitle2">{tooltip.node.label}</Typography>
              {alignment[tooltip.node.id as keyof typeof alignment] && (
                <>
                  <Typography variant="caption" color={palette.textSecondary}>
                    {alignment[tooltip.node.id as keyof typeof alignment].snomed} — {alignment[tooltip.node.id as keyof typeof alignment].label}
                  </Typography>
                  <Typography variant="caption" color={palette.textSecondary} display="block">
                    Similarity: {alignment[tooltip.node.id as keyof typeof alignment].similarity.toFixed(2)}
                  </Typography>
                </>
              )}
            </Box>
          )}
        </Box>
      </Paper>

      <Paper sx={{ p: 2.5, border: `1px solid ${palette.border}`, boxShadow: "none", mb: 2 }}>
        <Typography variant="subtitle2" color={palette.textSecondary} gutterBottom>
          Grounding spectrum — {aggregateAligned} of {totalNodes} features aligned to SNOMED-CT ({(aggregateScore * 100).toFixed(1)}%)
        </Typography>
        <Box
          sx={{
            height: 12,
            borderRadius: 8,
            background: "linear-gradient(90deg, #A32D2D 0%, #854F0B 50%, #0F6E56 100%)",
            position: "relative",
          }}
        >
          {Object.entries(alignment).map(([key, value]) => (
            <Box
              key={key}
              sx={{
                position: "absolute",
                left: `${value.similarity * 100}%`,
                top: -4,
                width: 10,
                height: 10,
                borderRadius: "50%",
                background: "#FFFFFF",
                border: `2px solid ${palette.textPrimary}`,
                transform: "translateX(-50%)",
              }}
            />
          ))}
        </Box>
      </Paper>

      <Paper sx={{ p: 2, border: `1px solid ${palette.border}`, boxShadow: "none", mb: 2 }}>
        <Button size="small" onClick={() => setShowPath((prev) => !prev)}>
          {showPath ? "Hide verified ontological pathway" : "Show verified ontological pathway"}
        </Button>
        <Collapse in={showPath}>
          <Box mt={2} display="flex" flexDirection="column" gap={1}>
            <Typography variant="subtitle2" color={palette.textSecondary}>
              Verified ontological pathway
            </Typography>
            <Typography variant="body2">SNOMED:77386006 Pregnancy</Typography>
            <Typography variant="body2">└ complication_of → SNOMED:38341003 Hypertensive disorder</Typography>
            <Typography variant="body2">   └ subtype → SNOMED:398254007 Preeclampsia</Typography>
            <Typography variant="body2">      ├ symptom → SNOMED:63102001 Visual disturbance</Typography>
            <Typography variant="body2">      ├ symptom → SNOMED:29738008 Proteinuria</Typography>
            <Typography variant="body2">      ├ symptom → SNOMED:79922009 Epigastric pain</Typography>
            <Typography variant="body2">      ├ symptom → SNOMED:267038008 Edema</Typography>
            <Typography variant="body2">      └ finding → SNOMED:166603001 Liver function test abnormal</Typography>
          </Box>
        </Collapse>
      </Paper>

      <Paper sx={{ p: 2.5, border: `1px solid ${palette.border}`, boxShadow: "none" }}>
        <Typography variant="subtitle2" color={palette.textSecondary} gutterBottom>
          Interpretation
        </Typography>
        <Typography variant="body2" color={palette.textPrimary}>
          The model's internal reasoning chain for this clinical prompt traces through 11 features that align to verified SNOMED-CT concepts with high similarity.
          The chain follows a clinically sound pathway: pregnancy → hypertensive disorder → preeclampsia → diagnostic criteria (visual disturbances, proteinuria).
          One feature (hemorrhage) did not align strongly to the preeclampsia pathway, suggesting this diagnostic consideration drew from broader statistical patterns rather than structured clinical reasoning.
          Overall grounding density: 91.7%.
        </Typography>
      </Paper>
    </>
  );

  if (embedded) {
    return <Box>{content}</Box>;
  }

  return (
    <Box sx={{ background: palette.background, minHeight: "100vh", py: 6 }}>
      <Box maxWidth={1100} mx="auto" display="flex" flexDirection="column" gap={3}>
        <Box>
          <Typography variant="h5" fontWeight={600} color={palette.textPrimary}>
            Attribution graph with grounding annotations
          </Typography>
          <Typography variant="body2" color={palette.textSecondary}>
            Preeclampsia diagnosis — internal reasoning chain mapped to SNOMED-CT
          </Typography>
        </Box>
        {content}
      </Box>
    </Box>
  );
};

export default AttributionGraphFigure;
