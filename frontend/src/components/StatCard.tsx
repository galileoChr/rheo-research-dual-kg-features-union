import { Box, Typography } from "@mui/material";
import { useRheoTheme } from "../hooks/useRheoTheme";

interface StatCardProps {
  value: string | number;
  label: string;
  sub?: string;
  accent?: string;
}

export function StatCard({ value, label, sub, accent }: StatCardProps) {
  const palette = useRheoTheme();
  return (
    <Box
      sx={{
        flex: 1,
        minWidth: 140,
        p: 2.5,
        borderRadius: 2,
        border: `1px solid ${palette.border}`,
        bgcolor: "background.paper",
      }}
    >
      <Typography
        variant="h4"
        fontWeight={700}
        sx={{ letterSpacing: "-0.04em", color: accent ?? "text.primary", lineHeight: 1 }}
      >
        {value}
      </Typography>
      <Typography variant="body2" color="text.secondary" sx={{ mt: 0.5, fontWeight: 500, fontSize: 12 }}>
        {label}
      </Typography>
      {sub && (
        <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 0.25, opacity: 0.7 }}>
          {sub}
        </Typography>
      )}
    </Box>
  );
}
