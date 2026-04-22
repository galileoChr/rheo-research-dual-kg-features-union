import { useTheme } from "@mui/material/styles";
import type { RheoPalette } from "../theme";

/** Returns the current Rheo semantic palette from the active MUI theme. */
export function useRheoTheme(): RheoPalette {
  return useTheme().rheo;
}
