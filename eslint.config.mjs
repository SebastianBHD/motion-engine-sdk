import js from "@eslint/js";
import { defineConfig, globalIgnores } from "eslint/config";
import tseslint from "typescript-eslint";

export default defineConfig([
  globalIgnores(["dist/**", "node_modules/**", "public/mediapipe/**", "public/onnxruntime/**", "test-results/**", "playwright-report/**"]),
  js.configs.recommended,
  ...tseslint.configs.recommended,
  // Plain ES modules (Node scripts, Web Worker modules) run in environments whose globals ESLint cannot infer.
  { files: ["**/*.mjs"], rules: { "no-undef": "off" } },
  {
    rules: { "@typescript-eslint/no-unused-vars": ["warn", { argsIgnorePattern: "^_", varsIgnorePattern: "^_" }] },
  },
]);
