import { createGetUrl } from "fumadocs-core/source";

export const appName = "Binal";
// The site is served under /binal (GitHub Pages project site), so every
// docs URL carries the base. Keep this in sync with `base` in astro.config.mjs.
export const siteBase = "/binal";
export const docsRoute = "/binal/docs";
export const docsImageRoute = "/binal/og/docs";

// fill this with your actual GitHub info, for example:
export const gitConfig = {
  user: "oceanus403",
  repo: "binal",
  branch: "main",
};

const getImageUrl = createGetUrl(docsImageRoute);

export function getPageImageUrl(page: { slugs: string[]; locale?: string }) {
  const segments = [...page.slugs, "image.webp"];

  return { segments, url: getImageUrl(segments, page.locale) };
}
