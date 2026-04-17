import { createTheme } from "@mui/material/styles";

const palette = {
  grounded: { main: "#0F6E56", light: "#E1F5EE" },
  features: { main: "#185FA5", light: "#E6F1FB" },
  translation: { main: "#854F0B", light: "#FAEEDA" },
  partial: { main: "#993C1D", light: "#FAECE7" },
  ungrounded: { main: "#A32D2D", light: "#FCEBEB" },
  neutral: { main: "#5F5E5A", light: "#F1EFE8" },
  background: "#FAFAF7",
  card: "#FFFFFF",
  text: { primary: "#2C2C2A", secondary: "#5F5E5A", tertiary: "#888780" },
  border: "rgba(0,0,0,0.08)"
};

const theme = createTheme({
  palette: {
    mode: "light",
    background: {
      default: palette.background,
      paper: palette.card
    },
    text: {
      primary: palette.text.primary,
      secondary: palette.text.secondary
    },
    primary: {
      main: palette.grounded.main
    },
    secondary: {
      main: palette.features.main
    }
  },
  typography: {
    fontFamily:
      '"Anthropic Sans", "General Sans", "Satoshi", system-ui, -apple-system, "Segoe UI", sans-serif',
    body2: {
      color: palette.text.secondary
    }
  },
  shape: {
    borderRadius: 12
  },
  components: {
    MuiButton: {
      styleOverrides: {
        root: {
          textTransform: "none",
          boxShadow: "none",
          border: `1px solid ${palette.border}`
        }
      }
    },
    MuiCard: {
      styleOverrides: {
        root: {
          border: `1px solid ${palette.border}`,
          boxShadow: "none"
        }
      }
    }
  }
});

export default theme;
export { palette };

