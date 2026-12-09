import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Static HTML/JS in `out/`, served from S3 behind CloudFront; the page talks to the API from the browser.
  output: "export",
};

export default nextConfig;
