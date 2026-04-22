import { createTheme, type Theme } from "@mui/material/styles";

// ── Palette shape ───────────────────────────────────────────────────────────
export interface RheoPalette {
  grounded:    { main: string; light: string };
  features:    { main: string; light: string };
  translation: { main: string; light: string };
  partial:     { main: string; light: string };
  ungrounded:  { main: string; light: string };
  neutral:     { main: string; light: string };
  token:       { main: string; light: string }; // completion-token nodes
  background:  string;
  card:        string;
  text:        { primary: string; secondary: string; tertiary: string };
  border:      string;
}

export type ThemeId = "light" | "dark" | "midnight" | "sand";

export interface RheoThemeDef {
  id: ThemeId;
  label: string;
  emoji: string;
  rheo: RheoPalette;
}

// ── MUI type augmentation ───────────────────────────────────────────────────
declare module "@mui/material/styles" {
  interface Theme   { rheo: RheoPalette; }
  interface ThemeOptions { rheo: RheoPalette; }
}

// ── Theme definitions ───────────────────────────────────────────────────────
const themes: Record<ThemeId, RheoThemeDef> = {
  light: {
    id: "light", label: "Light", emoji: "☀️",
    rheo: {
      grounded:    { main: "#0F6E56", light: "#E1F5EE" },
      features:    { main: "#185FA5", light: "#E6F1FB" },
      translation: { main: "#854F0B", light: "#FAEEDA" },
      partial:     { main: "#854F0B", light: "#FAEEDA" },
      ungrounded:  { main: "#A32D2D", light: "#FCEBEB" },
      neutral:     { main: "#5F5E5A", light: "#F1EFE8" },
      token:       { main: "#185FA5", light: "#EDF3FB" },
      background:  "#FAFAF7",
      card:        "#FFFFFF",
      text:        { primary: "#2C2C2A", secondary: "#5F5E5A", tertiary: "#888780" },
      border:      "rgba(0,0,0,0.08)",
    },
  },
  dark: {
    id: "dark", label: "Dark", emoji: "🌙",
    rheo: {
      grounded:    { main: "#2DBF96", light: "#0A2E22" },
      features:    { main: "#5BA4E5", light: "#0D1F35" },
      translation: { main: "#E8943A", light: "#2E1C06" },
      partial:     { main: "#E8943A", light: "#2E1C06" },
      ungrounded:  { main: "#E05C5C", light: "#2E0E0E" },
      neutral:     { main: "#888784", light: "#2A2A28" },
      token:       { main: "#5BA4E5", light: "#0D1F35" },
      background:  "#1A1A18",
      card:        "#252523",
      text:        { primary: "#E5E4E0", secondary: "#9B9A96", tertiary: "#666460" },
      border:      "rgba(255,255,255,0.08)",
    },
  },
  midnight: {
    id: "midnight", label: "Midnight", emoji: "🌌",
    rheo: {
      grounded:    { main: "#3FB950", light: "#0A2115" },
      features:    { main: "#58A6FF", light: "#0C1F3A" },
      translation: { main: "#E3B341", light: "#271E05" },
      partial:     { main: "#E3B341", light: "#271E05" },
      ungrounded:  { main: "#F85149", light: "#2D0C0A" },
      neutral:     { main: "#8B949E", light: "#161B22" },
      token:       { main: "#58A6FF", light: "#0C1F3A" },
      background:  "#0D1117",
      card:        "#161B22",
      text:        { primary: "#C9D1D9", secondary: "#8B949E", tertiary: "#6E7681" },
      border:      "rgba(255,255,255,0.07)",
    },
  },
  sand: {
    id: "sand", label: "Sand", emoji: "🏜️",
    rheo: {
      grounded:    { main: "#5C7A1F", light: "#EBF0D6" },
      features:    { main: "#4A6FA5", light: "#DDE7F4" },
      translation: { main: "#8B6914", light: "#F5EBD0" },
      partial:     { main: "#8B6914", light: "#F5EBD0" },
      ungrounded:  { main: "#943030", light: "#F5E0E0" },
      neutral:     { main: "#7A6B52", light: "#EDE7DB" },
      token:       { main: "#4A6FA5", light: "#DDE7F4" },
      background:  "#F5EFE0",
      card:        "#FAF6ED",
      text:        { primary: "#2C2416", secondary: "#7A6B52", tertiary: "#A49880" },
      border:      "rgba(0,0,0,0.07)",
    },
  },
};

// ── Theme builder ───────────────────────────────────────────────────────────
export function buildTheme(id: ThemeId): Theme {
  const def = themes[id];
  const r = def.rheo;
  const isDark = id === "dark" || id === "midnight";

  return createTheme({
    rheo: r,
    palette: {
      mode: isDark ? "dark" : "light",
      background: { default: r.background, paper: r.card },
      text:        { primary: r.text.primary, secondary: r.text.secondary },
      primary:     { main: r.grounded.main },
      secondary:   { main: r.features.main },
    },
    typography: {
      fontFamily: '"General Sans", "Satoshi", system-ui, -apple-system, "Segoe UI", sans-serif',
      body2: { color: r.text.secondary },
    },
    shape: { borderRadius: 12 },
    components: {
      MuiButton: {
        styleOverrides: {
          root: { textTransform: "none", boxShadow: "none", border: `1px solid ${r.border}` },
          contained: { border: "none" },
        },
      },
      MuiCard: {
        styleOverrides: { root: { border: `1px solid ${r.border}`, boxShadow: "none" } },
      },
      MuiPaper: {
        styleOverrides: { root: { backgroundImage: "none" } },
      },
      MuiAccordion: {
        styleOverrides: { root: { backgroundImage: "none" } },
      },
      MuiTextField: {
        styleOverrides: {
          root: {
            "& .MuiOutlinedInput-root": {
              "& fieldset": { borderColor: r.border },
            },
          },
        },
      },
      MuiTab: {
        styleOverrides: { root: { textTransform: "none" } },
      },
    },
  });
}

export const themeList: RheoThemeDef[] = Object.values(themes);
export { themes };

// Default export: light theme (used as fallback)
export default buildTheme("light");
export { type RheoPalette as palette };
