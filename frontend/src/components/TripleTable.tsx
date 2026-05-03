import {
  Box,
  Chip,
  MenuItem,
  Select,
  TextField,
  Typography,
} from "@mui/material";
import { useMemo, useState } from "react";
import type { LinkedTriple } from "../types";
import { useRheoTheme } from "../hooks/useRheoTheme";

const TAG_COLORS: Record<string, string> = {
  disorder: "#e15759",
  finding: "#4e79a7",
  body_structure: "#59a14f",
  organism: "#f28e2b",
  substance: "#17becf",
  procedure: "#9c755f",
  morphologic_abnormality: "#edc948",
  qualifier_value: "#bab0ac",
};

interface TripleTableProps {
  triples: LinkedTriple[];
}

export function TripleTable({ triples }: TripleTableProps) {
  const palette = useRheoTheme();
  const [search, setSearch] = useState("");
  const [predFilter, setPredFilter] = useState("ALL");
  const [expanded, setExpanded] = useState<number | null>(null);

  const predicates = useMemo(() => {
    const s = new Set(triples.map((t) => t.predicate));
    return ["ALL", ...Array.from(s).sort()];
  }, [triples]);

  const filtered = useMemo(() => {
    const q = search.toLowerCase();
    return triples.filter((t) => {
      const matchPred = predFilter === "ALL" || t.predicate === predFilter;
      const matchSearch =
        !q ||
        t.subject.toLowerCase().includes(q) ||
        t.object.toLowerCase().includes(q) ||
        t.evidence.toLowerCase().includes(q);
      return matchPred && matchSearch;
    });
  }, [triples, search, predFilter]);

  function linkBadge(sctid: string | null, score: number) {
    if (!sctid) return <span style={{ color: "#aaa", fontSize: 10 }}>unlinked</span>;
    const ok = score >= 80;
    return (
      <Box
        component="span"
        sx={{
          display: "inline-block",
          width: 8,
          height: 8,
          borderRadius: "50%",
          bgcolor: ok ? "#0f6e56" : "#e8943a",
          mr: 0.5,
          verticalAlign: "middle",
        }}
      />
    );
  }

  return (
    <Box>
      {/* Filters */}
      <Box sx={{ display: "flex", gap: 1.5, mb: 2, flexWrap: "wrap" }}>
        <TextField
          size="small"
          placeholder="Search entities or evidence…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          sx={{ minWidth: 240, flex: 1 }}
        />
        <Select
          size="small"
          value={predFilter}
          onChange={(e) => setPredFilter(e.target.value)}
          sx={{ minWidth: 180 }}
        >
          {predicates.map((p) => (
            <MenuItem key={p} value={p} sx={{ fontSize: 13 }}>
              {p}
            </MenuItem>
          ))}
        </Select>
        <Typography variant="caption" color="text.secondary" sx={{ alignSelf: "center", whiteSpace: "nowrap" }}>
          {filtered.length} / {triples.length}
        </Typography>
      </Box>

      {/* Triple rows */}
      <Box sx={{ display: "flex", flexDirection: "column", gap: 1 }}>
        {filtered.slice(0, 80).map((t, i) => (
          <Box
            key={i}
            onClick={() => setExpanded(expanded === i ? null : i)}
            sx={{
              p: 1.5,
              borderRadius: 1.5,
              border: `1px solid ${expanded === i ? palette.border : palette.border}`,
              bgcolor: expanded === i ? "background.paper" : "transparent",
              cursor: "pointer",
              "&:hover": { bgcolor: "background.paper" },
            }}
          >
            <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap" }}>
              {/* Subject */}
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                {linkBadge(t.subject_sctid, t.subject_match_score)}
                <Typography
                  variant="body2"
                  sx={{
                    fontWeight: 500,
                    fontSize: 12,
                    color: TAG_COLORS[t.subject_type] ?? "text.primary",
                  }}
                >
                  {t.subject}
                </Typography>
                <Typography variant="caption" sx={{ color: "text.secondary", fontSize: 10 }}>
                  [{t.subject_type}]
                </Typography>
              </Box>

              {/* Predicate */}
              <Chip
                label={t.predicate}
                size="small"
                sx={{
                  fontSize: 9,
                  height: 18,
                  bgcolor: `${palette.border}`,
                  fontWeight: 600,
                  fontFamily: "monospace",
                }}
              />

              {/* Object */}
              <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                {linkBadge(t.object_sctid, t.object_match_score)}
                <Typography
                  variant="body2"
                  sx={{
                    fontWeight: 500,
                    fontSize: 12,
                    color: TAG_COLORS[t.object_type] ?? "text.primary",
                  }}
                >
                  {t.object}
                </Typography>
                <Typography variant="caption" sx={{ color: "text.secondary", fontSize: 10 }}>
                  [{t.object_type}]
                </Typography>
              </Box>

              {/* Passage badge */}
              <Typography variant="caption" sx={{ color: "text.secondary", ml: "auto", fontSize: 10 }}>
                {t.passage_id}
              </Typography>
            </Box>

            {/* Expanded: evidence + SNOMED terms */}
            {expanded === i && (
              <Box sx={{ mt: 1, pl: 1, borderLeft: `2px solid ${palette.border}` }}>
                <Typography variant="caption" sx={{ color: "text.secondary", display: "block" }}>
                  Evidence: "{t.evidence}"
                </Typography>
                {t.subject_snomed_term && (
                  <Typography variant="caption" sx={{ color: "text.secondary", display: "block", mt: 0.5 }}>
                    Subject SNOMED: {t.subject_snomed_term} ({t.subject_sctid}, score {t.subject_match_score})
                  </Typography>
                )}
                {t.object_snomed_term && (
                  <Typography variant="caption" sx={{ color: "text.secondary", display: "block" }}>
                    Object SNOMED: {t.object_snomed_term} ({t.object_sctid}, score {t.object_match_score})
                  </Typography>
                )}
              </Box>
            )}
          </Box>
        ))}
        {filtered.length > 80 && (
          <Typography variant="caption" color="text.secondary" sx={{ textAlign: "center", py: 1 }}>
            Showing 80 of {filtered.length} — use filters to narrow
          </Typography>
        )}
      </Box>
    </Box>
  );
}
