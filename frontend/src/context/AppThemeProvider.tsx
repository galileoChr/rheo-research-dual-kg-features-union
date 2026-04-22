import { CssBaseline, ThemeProvider } from "@mui/material";
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { buildTheme, themeList, type ThemeId } from "../theme";

const STORAGE_KEY = "rheo_theme";

interface ThemeCtx {
  themeId: ThemeId;
  setThemeId: (id: ThemeId) => void;
}

const ThemeCtx = createContext<ThemeCtx>({ themeId: "light", setThemeId: () => {} });

export function useThemeId() {
  return useContext(ThemeCtx);
}

function readThemeId(): ThemeId {
  try {
    const saved = localStorage.getItem(STORAGE_KEY) as ThemeId | null;
    if (saved && themeList.some((t) => t.id === saved)) return saved;
  } catch {}
  // Auto-detect system dark mode preference on first visit
  if (typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches) {
    return "dark";
  }
  return "light";
}

export function AppThemeProvider({ children }: { children: ReactNode }) {
  const [themeId, setThemeIdState] = useState<ThemeId>(readThemeId);

  const setThemeId = (id: ThemeId) => {
    setThemeIdState(id);
    try { localStorage.setItem(STORAGE_KEY, id); } catch {}
  };

  const muiTheme = useMemo(() => buildTheme(themeId), [themeId]);

  return (
    <ThemeCtx.Provider value={{ themeId, setThemeId }}>
      <ThemeProvider theme={muiTheme}>
        <CssBaseline />
        {children}
      </ThemeProvider>
    </ThemeCtx.Provider>
  );
}
