import { defineConfig } from "cf/config";
import * as entrypoint from "./src/index.ts" with { type: "cf-worker" };

export default defineConfig({
	worker: {
		name: "vision-inspect-ai",
		compatibilityDate: "2026-12-06",
		entrypoint,
		observability: {
			enabled: true,
			traces: {
				enabled: true,
			},
		},
	},
});
