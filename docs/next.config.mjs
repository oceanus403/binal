import { createMDX } from 'fumadocs-mdx/next';

const withMDX = createMDX();

/** @type {import('next').NextConfig} */
const config = {
  reactStrictMode: true,
  // Static export for GitHub Pages (project site at /binal).
  output: 'export',
  basePath: '/binal',
  images: {
    unoptimized: true,
  },
};

export default withMDX(config);
