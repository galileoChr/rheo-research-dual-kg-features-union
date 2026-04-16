import { createTheme } from "@mui/material/styles";

const theme = createTheme({
  palette: {
    mode: "light",
    background: {
      default: "#FAFAF7",
      paper: "#FFFFFF",
    },
    text: {
      primary: "#2C2C2A",
      secondary: "#5F5E5A",
      disabled: "#888780",
    },
    primary: {
      main: "#0F6E56",
      light: "#E1F5EE",
      contrastText: "#FFFFFF",
    },
    secondary: {
      main: "#185FA5",
      light: "#E6F1FB",
      contrastText: "#FFFFFF",
    },
    warning: {
      main: "#993C1D",
      light: "#FAECE7",
    },
    error: {
      main: "#A32D2D",
      light: "#FCEBEB",
    },
    info: {
      main: "#854F0B",
      light: "#FAEEDA",
    },
    divider: "rgba(0,0,0,0.08)",
  },
  typography: {
    fontFamily: "Anthropic Sans, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
    h1: { fontWeight: 600 },
    h2: { fontWeight: 600 },
    h3: { fontWeight: 600 },
    button: { textTransform: "none", fontWeight: 600 },
  },
  shape: {
    borderRadius: 12,
  },
  components: {
    MuiPaper: {
      styleOverrides: {
        root: {
          border: "1px solid rgba(0,0,0,0.08)",
          boxShadow: "none",
        },
      },
    },
    MuiCard: {
      styleOverrides: {
        root: {
          border: "1px solid rgba(0,0,0,0.08)",
          boxShadow: "none",
        },
      },
    },
    MuiButton: {
      styleOverrides: {
        root: {
          boxShadow: "none",
          border: "1px solid rgba(0,0,0,0.12)",
        },
      },
    },
  },
});

export default theme;
