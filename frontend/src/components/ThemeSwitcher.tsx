import { Box, IconButton, Paper, Popover, Tooltip, Typography, useTheme } from "@mui/material";
import { useState } from "react";
import { useThemeId } from "../context/AppThemeProvider";
import { themeList } from "../theme";

export default function ThemeSwitcher() {
  const { themeId, setThemeId } = useThemeId();
  const theme = useTheme();
  const [anchor, setAnchor] = useState<HTMLButtonElement | null>(null);
  const current = themeList.find((t) => t.id === themeId)!;

  return (
    <>
      <Tooltip title="Switch theme" placement="bottom">
        <IconButton
          size="small"
          onClick={(e) => setAnchor(e.currentTarget)}
          sx={{
            width: 34,
            height: 34,
            fontSize: 16,
            border: `1px solid ${theme.rheo.border}`,
            borderRadius: 2,
            bgcolor: theme.rheo.card,
            "&:hover": { bgcolor: theme.rheo.neutral.light },
          }}
          aria-label="Switch theme"
        >
          {current.emoji}
        </IconButton>
      </Tooltip>

      <Popover
        open={Boolean(anchor)}
        anchorEl={anchor}
        onClose={() => setAnchor(null)}
        anchorOrigin={{ vertical: "bottom", horizontal: "right" }}
        transformOrigin={{ vertical: "top", horizontal: "right" }}
        slotProps={{
          paper: {
            sx: {
              mt: 1,
              border: `1px solid ${theme.rheo.border}`,
              boxShadow: "0 8px 24px rgba(0,0,0,0.12)",
              borderRadius: 2.5,
              overflow: "hidden",
              minWidth: 180,
            },
          },
        }}
      >
        <Box sx={{ p: 1.5 }}>
          <Typography
            variant="caption"
            sx={{
              display: "block",
              px: 1,
              pb: 1,
              fontWeight: 700,
              letterSpacing: "0.08em",
              color: "text.secondary",
            }}
          >
            THEME
          </Typography>
          {themeList.map((t) => {
            const active = t.id === themeId;
            return (
              <Box
                key={t.id}
                onClick={() => { setThemeId(t.id); setAnchor(null); }}
                sx={{
                  display: "flex",
                  alignItems: "center",
                  gap: 1.5,
                  px: 1.25,
                  py: 0.9,
                  borderRadius: 1.5,
                  cursor: "pointer",
                  bgcolor: active ? theme.rheo.grounded.light : "transparent",
                  "&:hover": { bgcolor: active ? theme.rheo.grounded.light : theme.rheo.neutral.light },
                  transition: "background 0.12s",
                }}
              >
                {/* Colour swatch */}
                <Box
                  sx={{
                    width: 28,
                    height: 20,
                    borderRadius: 1,
                    bgcolor: t.rheo.background,
                    border: `2px solid ${active ? t.rheo.grounded.main : t.rheo.border}`,
                    flexShrink: 0,
                    position: "relative",
                    overflow: "hidden",
                  }}
                >
                  {/* Mini accent stripe */}
                  <Box
                    sx={{
                      position: "absolute",
                      right: 0,
                      top: 0,
                      bottom: 0,
                      width: "35%",
                      bgcolor: t.rheo.grounded.main,
                    }}
                  />
                </Box>
                <Typography
                  variant="body2"
                  fontWeight={active ? 700 : 400}
                  color={active ? theme.rheo.grounded.main : "text.primary"}
                  sx={{ fontSize: 13 }}
                >
                  {t.label}
                </Typography>
                {active && (
                  <Box
                    sx={{
                      ml: "auto",
                      width: 6,
                      height: 6,
                      borderRadius: "50%",
                      bgcolor: theme.rheo.grounded.main,
                    }}
                  />
                )}
              </Box>
            );
          })}
        </Box>
      </Popover>
    </>
  );
}
