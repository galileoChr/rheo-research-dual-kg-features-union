import AutoGraphIcon from "@mui/icons-material/AutoGraph";
import HubIcon from "@mui/icons-material/Hub";
import InfoOutlinedIcon from "@mui/icons-material/InfoOutlined";
import TimelineIcon from "@mui/icons-material/Timeline";
import {
  Box,
  Chip,
  Divider,
  LinearProgress,
  Typography,
  useMediaQuery,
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
        p: { xs: 1.25, sm: 1.5 },
        border: `1px solid ${theme.rheo.border}`,
        bgcolor: "background.paper",
        minWidth: 0,
      }}
    >
      <Box sx={{ display: "flex", alignItems: "center", gap: 0.75, mb: 0.5, color: "text.secondary" }}>
        {icon}
        <Typography variant="caption" sx={{ fontSize: 10, fontWeight: 700, textTransform: "uppercase" }}>
          {label}
        </Typography>
      </Box>
      <Typography variant="h5" sx={{ fontWeight: 750, letterSpacing: 0, fontSize: { xs: 22, sm: 24 } }}>
        {value}
      </Typography>
    </Box>
  );
}

function TipBox({ title, body }: { title: string; body: string }) {
  const theme = useTheme();
  return (
    <Box
      sx={{
        p: 1.5,
        border: `1px solid ${theme.rheo.border}`,
        bgcolor: theme.palette.mode === "dark" ? "rgba(255,255,255,0.025)" : "#f8fafc",
      }}
    >
      <Box sx={{ display: "flex", alignItems: "center", gap: 0.75, mb: 0.5 }}>
        <InfoOutlinedIcon sx={{ fontSize: 14, color: theme.rheo.features.main }} />
        <Typography variant="caption" sx={{ fontWeight: 900, textTransform: "uppercase", color: "text.secondary" }}>
          {title}
        </Typography>
      </Box>
      <Typography variant="caption" color="text.secondary" sx={{ display: "block", lineHeight: 1.55 }}>
        {body}
      </Typography>
    </Box>
  );
}

function ChainCard({ chain, index }: { chain: LogicChain; index: number }) {
  const theme = useTheme();
  const compact = useMediaQuery(theme.breakpoints.down("sm"));
  const strongest = chain.edges.reduce((best, edge) => (edge.weight > best.weight ? edge : best), chain.edges[0]);

  const frameCard = (frame: LogicChain["frames"][number]) => (
    <Box
      sx={{
        p: 1.25,
        border: `1px solid ${theme.rheo.border}`,
        bgcolor: theme.palette.mode === "dark" ? "rgba(255,255,255,0.03)" : "#fafafa",
        display: "flex",
        flexDirection: "column",
        gap: 1,
      }}
    >
      <Box sx={{ display: "flex", justifyContent: "space-between", gap: 1, alignItems: "flex-start" }}>
        <RoleChip role={frame.role} />
        <Typography variant="caption" color="text.secondary" sx={{ fontSize: 10, textAlign: "right" }}>
          {frame.section}
        </Typography>
      </Box>
      <Typography variant="body2" sx={{ fontSize: 12.5, lineHeight: 1.45 }}>
        {frame.text}
      </Typography>
    </Box>
  );

  const bridgeCard = (edge: LogicChain["edges"][number]) => (
    <Box
      sx={{
        ml: 1.25,
        pl: 1.5,
        py: 1,
        borderLeft: `2px solid ${theme.rheo.features.main}`,
        bgcolor: theme.palette.mode === "dark" ? "rgba(88,166,255,0.05)" : "rgba(24,95,165,0.045)",
      }}
    >
      <Typography variant="caption" sx={{ display: "block", fontSize: 10, fontWeight: 900, color: theme.rheo.features.main }}>
        {humanize(edge.type)}
      </Typography>
      <LinearProgress
        variant="determinate"
        value={Math.min(100, edge.weight * 100)}
        sx={{ height: 4, borderRadius: 0, my: 0.75, maxWidth: 180 }}
      />
      <Typography variant="caption" color="text.secondary" sx={{ display: "block", fontSize: 10.5, lineHeight: 1.45 }}>
        {edge.reason} · weight {edge.weight.toFixed(2)}
      </Typography>
    </Box>
  );

  return (
    <Box
      sx={{
        border: `1px solid ${theme.rheo.border}`,
        bgcolor: "background.paper",
        p: { xs: 1.25, sm: 2 },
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

      {compact ? (
        <Box sx={{ display: "flex", flexDirection: "column", gap: 0.75 }}>
          {chain.frames.map((frame, frameIndex) => (
            <Box key={frame.frame_id}>
              {frameCard(frame)}
              {frameIndex < chain.edges.length && bridgeCard(chain.edges[frameIndex])}
            </Box>
          ))}
        </Box>
      ) : (
        <Box sx={{ display: "flex", alignItems: "stretch", gap: 1, overflowX: "auto", pb: 1 }}>
          {chain.frames.map((frame, frameIndex) => (
            <Box key={frame.frame_id} sx={{ display: "flex", alignItems: "center", gap: 1, minWidth: 0 }}>
              <Box
                sx={{
                  width: 280,
                  minHeight: 118,
                }}
              >
                {frameCard(frame)}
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
      )}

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
  const topChainType =
    Object.entries(data.summary.chain_types)
      .sort((a, b) => b[1] - a[1])[0]?.[0]
      ?.replace(/_/g, " ") ?? "none";

  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 3 }}>
      <Box sx={{ display: "grid", gridTemplateColumns: { xs: "repeat(3, minmax(0, 1fr))", sm: "repeat(3, minmax(0, 170px))" }, gap: { xs: 1, sm: 2 } }}>
        <MetricTile icon={<AutoGraphIcon sx={{ fontSize: 15 }} />} value={data.summary.frames} label="Frames" />
        <MetricTile icon={<HubIcon sx={{ fontSize: 15 }} />} value={data.summary.edges} label="Bridge edges" />
        <MetricTile icon={<TimelineIcon sx={{ fontSize: 15 }} />} value={data.summary.chains} label="Logic chains" />
      </Box>

      <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", md: "repeat(3, 1fr)" }, gap: 1.5 }}>
        <TipBox
          title="Frame"
          body="A frame is one sentence-level unit: its source text, section, role, anchors, and numbers. Frames are the graph nodes."
        />
        <TipBox
          title="Bridge"
          body="A bridge is a candidate connection between frames. It explains why composition may be reasonable, but it is not proof by itself."
        />
        <TipBox
          title="Chain count"
          body={
            data.summary.chains === 100
              ? `The top-100 cap was reached. Read this as at least 100 candidate paths, dominated by ${topChainType}.`
              : `${data.summary.chains} candidate paths passed the current filters.`
          }
        />
      </Box>

      <Box
        sx={{
          display: "grid",
          gridTemplateColumns: { xs: "1fr", md: "1fr 1fr" },
          gap: 2,
        }}
      >
        <Box sx={{ p: { xs: 1.5, sm: 2 }, border: `1px solid ${theme.rheo.border}`, bgcolor: "background.paper" }}>
          <Typography variant="body2" fontWeight={700} gutterBottom>
            Frame roles
          </Typography>
          <Box sx={{ display: "flex", gap: 0.75, flexWrap: "wrap" }}>
            {roleRows.map(([role, count]) => (
              <Chip key={role} label={`${role}: ${count}`} size="small" sx={{ fontSize: 10, height: 23 }} />
            ))}
          </Box>
        </Box>
        <Box sx={{ p: { xs: 1.5, sm: 2 }, border: `1px solid ${theme.rheo.border}`, bgcolor: "background.paper" }}>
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
            Each node is a sentence-level frame. Edges show why two frames are connected. Click a node to bring its
            local neighborhood into focus; click a bridge to inspect the exact source and target sentences.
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
          These are ranked candidate paths, not final clinical claims. The first 16 are shown for inspection. Many
          may belong to the same reasoning family, so read them as examples of document structure rather than a count
          of unique medical conclusions.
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
