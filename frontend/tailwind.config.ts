import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        cream: {
          canvas: "#F5F1E9",
          surface: "#FDFCF9",
          border: "#E3DDD2",
          ink: "#23211E",
          muted: "#6B665D",
        },
        graphite: {
          canvas: "#121211",
          surface: "#1A1A18",
          border: "#2D2C28",
          ink: "#F2EFE8",
          muted: "#A09A90",
        },
      },
    },
  },
  plugins: [],
};

export default config;
