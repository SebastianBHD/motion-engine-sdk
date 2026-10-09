import path from "node:path";
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Pin the workspace root (a lockfile higher up the tree would otherwise be picked).
  turbopack: { root: path.resolve(__dirname) },
};

export default nextConfig;
