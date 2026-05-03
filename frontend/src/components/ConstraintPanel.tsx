import { Box, Typography } from "@mui/material";
import { useMemo } from "react";
import type { LinkedTriple, ReasoningChain } from "../types";
import { useRheoTheme } from "../hooks/useRheoTheme";

// Lightweight TypeScript port of reasoning_constraints.py

const REVERSED: Set<string> = new Set([
  "disorder|TREATS|substance",
  "disorder|TREATS|procedure",
  "organism|CAUSATIVE_AGENT|disorder",
  "substance|CAUSATIVE_AGENT|disorder",
  "disorder|IS_A|finding",
  "finding|IS_A|disorder",
  "procedure|INDICATES|finding",
]);

const VALID_CONTRACTS: Set<string> = new Set([
  "disorder|IS_A|disorder", "finding|IS_A|finding", "body_structure|IS_A|body_structure",
  "organism|IS_A|organism", "substance|IS_A|substance", "procedure|IS_A|procedure",
  "morphologic_abnormality|IS_A|morphologic_abnormality", "qualifier_value|IS_A|qualifier_value",
  "disorder|FINDING_SITE|body_structure", "finding|FINDING_SITE|body_structure", "procedure|FINDING_SITE|body_structure",
  "disorder|ASSOCIATED_MORPHOLOGY|morphologic_abnormality", "finding|ASSOCIATED_MORPHOLOGY|morphologic_abnormality",
  "disorder|CAUSATIVE_AGENT|organism", "disorder|CAUSATIVE_AGENT|substance", "finding|CAUSATIVE_AGENT|organism",
  "substance|TREATS|disorder", "procedure|TREATS|disorder",
  "substance|CONTRAINDICATES|disorder", "substance|CONTRAINDICATES|finding",
  "disorder|HAS_CLINICAL_FINDING|finding", "organism|HAS_CLINICAL_FINDING|finding", "procedure|HAS_CLINICAL_FINDING|finding",
  "finding|INDICATES|procedure", "finding|INDICATES|disorder", "disorder|INDICATES|procedure",
  "finding|FINDING_METHOD|procedure", "disorder|DIAGNOSED_BY|procedure", "finding|DIAGNOSED_BY|procedure",
  "finding|RISK_FACTOR_FOR|disorder", "disorder|RISK_FACTOR_FOR|disorder",
  "qualifier_value|RISK_FACTOR_FOR|disorder", "substance|RISK_FACTOR_FOR|disorder",
  "disorder|OCCURS_IN|qualifier_value", "finding|OCCURS_IN|qualifier_value", "disorder|OCCURS_IN|body_structure",
  "disorder|SEVERITY|qualifier_value", "finding|SEVERITY|qualifier_value",
  "procedure|METHOD|qualifier_value", "procedure|METHOD|procedure",
  "substance|HAS_ACTIVE_INGREDIENT|substance",
]);

function tripleKey(t: LinkedTriple) {
  return `${t.subject_type}|${t.predicate}|${t.object_type}`;
}

interface Metric {
  label: string;
  value: string;
  pass: boolean;
  detail: string;
}

interface ConstraintPanelProps {
  triples: LinkedTriple[];
  chains: ReasoningChain[];
}

export function ConstraintPanel({ triples, chains }: ConstraintPanelProps) {
  const palette = useRheoTheme();

  const metrics: Metric[] = useMemo(() => {
    // 1. Directional integrity
    const reversed = triples.filter((t) => REVERSED.has(tripleKey(t)));
    const reversalRate = reversed.length / Math.max(1, triples.length);

    // 2. Type compatibility
    const typeIncompat = triples.filter((t) => !VALID_CONTRACTS.has(tripleKey(t)));
    const compatRate = 1 - typeIncompat.length / Math.max(1, triples.length);

    // 3. Evidence grounding
    const ungrounded = triples.filter((t) => !t.evidence?.trim());
    const groundRate = 1 - ungrounded.length / Math.max(1, triples.length);

    // 4. Chain acyclicity
    const circular = chains.filter((c) => {
      const seen = new Set<string>();
      for (const id of c.node_ids) {
        if (seen.has(id)) return true;
        seen.add(id);
      }
      return false;
    });

    // 5. Composition continuity
    const broken = chains.filter((c) =>
      c.edges.some((e, i) => {
        const next = c.edges[i + 1];
        return next && e.target_tag !== next.source_tag;
      })
    );

    // 6. Motif coverage
    const meanCov = chains.reduce((s, c) => s + c.motif_coverage, 0) / Math.max(1, chains.length);

    return [
      {
        label: "Directional integrity",
        value: `${(100 - reversalRate * 100).toFixed(1)}%`,
        pass: reversalRate < 0.05,
        detail: `${reversed.length} reversed triples (alarm >5%)`,
      },
      {
        label: "Type compatibility",
        value: `${(compatRate * 100).toFixed(1)}%`,
        pass: compatRate >= 0.50,
        detail: `${typeIncompat.length} type-incompatible triples`,
      },
      {
        label: "Evidence grounding",
        value: `${(groundRate * 100).toFixed(1)}%`,
        pass: groundRate === 1.0,
        detail: ungrounded.length === 0 ? "All triples have source evidence" : `${ungrounded.length} ungrounded`,
      },
      {
        label: "Chain acyclicity",
        value: circular.length === 0 ? "✓ All" : `${chains.length - circular.length}/${chains.length}`,
        pass: circular.length === 0,
        detail: circular.length === 0 ? "No circular chains" : `${circular.length} circular`,
      },
      {
        label: "Composition continuity",
        value: broken.length === 0 ? "✓ All" : `${chains.length - broken.length}/${chains.length}`,
        pass: broken.length === 0,
        detail: broken.length === 0 ? "All chains type-continuous" : `${broken.length} have type breaks`,
      },
      {
        label: "Motif grounding",
        value: `${(meanCov * 100).toFixed(1)}%`,
        pass: meanCov > 0,
        detail: `Mean edge coverage across ${chains.length} chains`,
      },
    ];
  }, [triples, chains]);

  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 1 }}>
      {metrics.map((m) => (
        <Box
          key={m.label}
          sx={{
            display: "flex",
            alignItems: "center",
            gap: 2,
            p: 1.5,
            borderRadius: 1.5,
            border: `1px solid ${palette.border}`,
            bgcolor: "background.paper",
          }}
        >
          <Box
            sx={{
              width: 8,
              height: 8,
              borderRadius: "50%",
              flexShrink: 0,
              bgcolor: m.pass ? "#0f6e56" : "#a32d2d",
            }}
          />
          <Typography variant="body2" sx={{ fontWeight: 500, minWidth: 180 }}>
            {m.label}
          </Typography>
          <Typography
            variant="body2"
            sx={{
              fontWeight: 700,
              fontFamily: "monospace",
              color: m.pass ? "#0f6e56" : "#a32d2d",
              minWidth: 60,
            }}
          >
            {m.value}
          </Typography>
          <Typography variant="caption" color="text.secondary">
            {m.detail}
          </Typography>
        </Box>
      ))}
    </Box>
  );
}
