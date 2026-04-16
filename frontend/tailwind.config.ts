import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#0f0f0e",
        domain: "#1D9E75",
        llm: "#185FA5",
        union: "#BA7517",
        danger: "#B23A3A"
      },
      fontFamily: {
        sans: ["\"General Sans\"", "system-ui", "sans-serif"],
        mono: ["\"JetBrains Mono\"", "ui-monospace", "SFMono-Regular", "monospace"]
      },
      boxShadow: {
        glowTeal: "0 0 35px rgba(29, 158, 117, 0.25)",
        glowAmber: "0 0 35px rgba(186, 117, 23, 0.25)",
        glowRed: "0 0 35px rgba(178, 58, 58, 0.25)"
      }
    }
  },
  plugins: []
} satisfies Config;
