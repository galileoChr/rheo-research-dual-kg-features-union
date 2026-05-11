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
        minWidth: 0,
        p: { xs: 1.5, sm: 2, md: 2.5 },
        borderRadius: { xs: 1, sm: 2 },
        border: `1px solid ${palette.border}`,
        bgcolor: "background.paper",
        overflow: "hidden",
      }}
    >
      <Typography
        variant="h4"
        fontWeight={700}
        sx={{
          letterSpacing: 0,
          color: accent ?? "text.primary",
          lineHeight: 1,
          fontSize: { xs: 22, sm: 28, md: 34 },
          wordBreak: "break-word",
        }}
      >
        {value}
      </Typography>
      <Typography variant="body2" color="text.secondary" sx={{ mt: 0.5, fontWeight: 500, fontSize: 12 }}>
        {label}
      </Typography>
      {sub && (
        <Typography
          variant="caption"
          color="text.secondary"
          sx={{ display: "block", mt: 0.25, opacity: 0.7, fontSize: { xs: 10.5, sm: 12 }, lineHeight: 1.35 }}
        >
          {sub}
        </Typography>
      )}
    </Box>
  );
}
