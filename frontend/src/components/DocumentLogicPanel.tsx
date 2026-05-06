import AutoGraphIcon from "@mui/icons-material/AutoGraph";
import HubIcon from "@mui/icons-material/Hub";
import TimelineIcon from "@mui/icons-material/Timeline";
import {
  Box,
  Chip,
  Divider,
  LinearProgress,
  Typography,
  useTheme,
} from "@mui/material";
import type { LogicChain, LogicGraphData } from "../types";
import { DocumentLogic3D } from "./DocumentLogic3D";

const ROLE_COLORS: Record<string, string> = {
  background: "#4e79a7",
  evidence: "#59a14f",
  method: "#9c755f",
  result: "#f28e2b",
  recommendation: "#2ca58d",
  gap: "#e15759",
  definition: "#7b61ff",
  statement: "#8c8c8c",
};

function humanize(value: string): string {
  return value.replace(/_/g, " ");
}

function RoleChip({ role }: { role: string }) {
  return (
    <Chip
      label={role}
      size="small"
      sx={{
        height: 22,
        fontSize: 10,
        fontWeight: 700,
        color: "#fff",
        bgcolor: ROLE_COLORS[role] ?? "#777",
        "& .MuiChip-label": { px: 0.75 },
      }}
    />
  );
}

function MetricTile({ icon, value, label }: { icon: React.ReactNode; value: string | number; label: string }) {
  const theme = useTheme();
  return (
    <Box
      sx={{
        p: 1.5,
        border: `1px solid ${theme.rheo.border}`,
        bgcolor: "background.paper",
        minWidth: 150,
      }}
    >
      <Box sx={{ display: "flex", alignItems: "center", gap: 0.75, mb: 0.5, color: "text.secondary" }}>
        {icon}
        <Typography variant="caption" sx={{ fontSize: 10, fontWeight: 700, textTransform: "uppercase" }}>
          {label}
        </Typography>
      </Box>
      <Typography variant="h5" sx={{ fontWeight: 750, letterSpacing: 0 }}>
        {value}
      </Typography>
    </Box>
  );
}

function ChainCard({ chain, index }: { chain: LogicChain; index: number }) {
  const theme = useTheme();
  const strongest = chain.edges.reduce((best, edge) => (edge.weight > best.weight ? edge : best), chain.edges[0]);
  return (
    <Box
      sx={{
        border: `1px solid ${theme.rheo.border}`,
        bgcolor: "background.paper",
        p: 2,
      }}
    >
      <Box sx={{ display: "flex", justifyContent: "space-between", gap: 2, flexWrap: "wrap", mb: 1.5 }}>
        <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap" }}>
          <Typography variant="caption" sx={{ fontWeight: 800, color: "text.secondary" }}>
            #{index + 1} · {chain.chain_id}
          </Typography>
          <Chip label={humanize(chain.chain_type)} size="small" sx={{ height: 22, fontSize: 10 }} />
        </Box>
        <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
          {typeof chain.score === "number" && (
            <Typography variant="caption" color="text.secondary">
              score {chain.score.toFixed(2)}
            </Typography>
          )}
          <Typography variant="caption" color="text.secondary">
            {chain.length} bridge{chain.length === 1 ? "" : "s"}
          </Typography>
        </Box>
      </Box>

      <Box sx={{ display: "flex", alignItems: "stretch", gap: 1, overflowX: "auto", pb: 1 }}>
        {chain.frames.map((frame, frameIndex) => (
          <Box key={frame.frame_id} sx={{ display: "flex", alignItems: "center", gap: 1, minWidth: 0 }}>
            <Box
              sx={{
                width: 280,
                minHeight: 118,
                p: 1.25,
                border: `1px solid ${theme.rheo.border}`,
                bgcolor: theme.palette.mode === "dark" ? "rgba(255,255,255,0.03)" : "#fafafa",
                display: "flex",
                flexDirection: "column",
                gap: 1,
              }}
            >
              <Box sx={{ display: "flex", justifyContent: "space-between", gap: 1 }}>
                <RoleChip role={frame.role} />
                <Typography variant="caption" color="text.secondary" sx={{ fontSize: 10 }}>
                  {frame.section}
                </Typography>
              </Box>
              <Typography variant="body2" sx={{ fontSize: 12.5, lineHeight: 1.45 }}>
                {frame.text}
              </Typography>
            </Box>
            {frameIndex < chain.edges.length && (
              <Box sx={{ width: 142, display: "flex", flexDirection: "column", justifyContent: "center", gap: 0.75 }}>
                <Typography variant="caption" sx={{ fontSize: 10, fontWeight: 800, color: theme.rheo.features.main }}>
                  {humanize(chain.edges[frameIndex].type)}
                </Typography>
                <LinearProgress
                  variant="determinate"
                  value={Math.min(100, chain.edges[frameIndex].weight * 100)}
                  sx={{ height: 4, borderRadius: 0 }}
                />
                <Typography variant="caption" color="text.secondary" sx={{ fontSize: 10 }}>
                  {chain.edges[frameIndex].reason}
                </Typography>
              </Box>
            )}
          </Box>
        ))}
      </Box>

      {strongest && (
        <Box sx={{ mt: 1, pt: 1, borderTop: `1px solid ${theme.rheo.border}` }}>
          <Typography variant="caption" color="text.secondary">
            Strongest bridge: <b>{humanize(strongest.type)}</b> via <b>{strongest.reason}</b> · weight{" "}
            {strongest.weight.toFixed(2)}
          </Typography>
        </Box>
      )}
    </Box>
  );
}

export function DocumentLogicPanel({ data }: { data: LogicGraphData }) {
  const theme = useTheme();
  const roleRows = Object.entries(data.summary.roles).sort((a, b) => b[1] - a[1]);
  const edgeRows = Object.entries(data.summary.edge_types).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const chains = data.chains.slice(0, 16);

  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 3 }}>
      <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
        <MetricTile icon={<AutoGraphIcon sx={{ fontSize: 15 }} />} value={data.summary.frames} label="Frames" />
        <MetricTile icon={<HubIcon sx={{ fontSize: 15 }} />} value={data.summary.edges} label="Bridge edges" />
        <MetricTile icon={<TimelineIcon sx={{ fontSize: 15 }} />} value={data.summary.chains} label="Logic chains" />
      </Box>

      <Box
        sx={{
          display: "grid",
          gridTemplateColumns: { xs: "1fr", md: "1fr 1fr" },
          gap: 2,
        }}
      >
        <Box sx={{ p: 2, border: `1px solid ${theme.rheo.border}`, bgcolor: "background.paper" }}>
          <Typography variant="body2" fontWeight={700} gutterBottom>
            Frame roles
          </Typography>
          <Box sx={{ display: "flex", gap: 0.75, flexWrap: "wrap" }}>
            {roleRows.map(([role, count]) => (
              <Chip key={role} label={`${role}: ${count}`} size="small" sx={{ fontSize: 10, height: 23 }} />
            ))}
          </Box>
        </Box>
        <Box sx={{ p: 2, border: `1px solid ${theme.rheo.border}`, bgcolor: "background.paper" }}>
          <Typography variant="body2" fontWeight={700} gutterBottom>
            Bridge types
          </Typography>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 0.75 }}>
            {edgeRows.map(([edgeType, count]) => (
              <Box key={edgeType} sx={{ display: "grid", gridTemplateColumns: "1fr auto", gap: 1 }}>
                <Typography variant="caption" color="text.secondary">
                  {humanize(edgeType)}
                </Typography>
                <Typography variant="caption" fontWeight={700}>
                  {count}
                </Typography>
              </Box>
            ))}
          </Box>
        </Box>
      </Box>

      <Divider />

      {data.graph && (
        <Box>
          <Typography variant="body2" fontWeight={700} gutterBottom>
            3D sentence bridge graph
          </Typography>
          <Typography variant="caption" color="text.secondary" sx={{ display: "block", mb: 2 }}>
            Each node is a sentence-level frame. Edges show why two frames are connected: role transitions, shared
            anchors, lexical overlap, or local text adjacency.
          </Typography>
          <DocumentLogic3D graph={data.graph} chains={data.chains} />
        </Box>
      )}

      <Divider />

      <Box>
        <Typography variant="body2" fontWeight={700} gutterBottom>
          Candidate document-logic chains
        </Typography>
        <Typography variant="caption" color="text.secondary" sx={{ display: "block", mb: 2 }}>
          These are not clinical causal chains yet. They are document-level bridges that explain how sparse article
          sentences can still connect through anchors, roles, and local argument structure.
        </Typography>
        <Box sx={{ display: "flex", flexDirection: "column", gap: 1.5 }}>
          {chains.map((chain, index) => (
            <ChainCard key={chain.chain_id} chain={chain} index={index} />
          ))}
        </Box>
      </Box>
    </Box>
  );
}
