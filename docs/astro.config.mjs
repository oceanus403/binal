// @ts-check
import { defineConfig } from "astro/config";
import tailwindcss from "@tailwindcss/vite";
import fumadocs from "@fumadocs/astro";

export default defineConfig({
  // Project site on GitHub Pages: https://oceanus403.github.io/binal/
  site: "https://oceanus403.github.io",
  base: "/binal",
  // Folder URLs (e.g. /docs/getting-started) resolve with a trailing slash.
  trailingSlash: "always",
  integrations: [
    fumadocs({
      components: "./src/components/mdx.tsx",
      includeProcessedMarkdown: true,
    }),
  ],
  vite: {
    plugins: [tailwindcss()],
  },
});
