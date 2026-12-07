const MODEL_METADATA = {
	model_version: "5.0.0-yolo26s-int8",
	architecture: "YOLO26s v5.0 (Dynamic INT8 Quantized ONNX)",
	model_url: "/models/yolo26s_int8.onnx",
	model_size_mb: 9.51,
	fp32_size_mb: 36.4,
	compression_ratio: "-73.9% vs FP32",
	input_size: 640,
	conf_threshold: 0.3,
	iou_threshold: 0.45,
	runtime: "Cloudflare Workers + ONNX Runtime Web (WebGPU / WASM Offline PWA)",
	dataset: {
		source: "v5.0-merged: ParsaVictor (cleaned) + keremberke + KubeEdge AOI",
		total_images: 5621,
		total_defects: 19580,
		val_precision: 0.914,
		val_recall: 0.859,
		val_map50: 0.923,
		val_map50_95: 0.589,
		highlights: {
			shifted_component_map50: 0.997,
			insufficient_solder_map50: 0.973,
			solder_void_map50: 0.972,
			physical_damage_map50: 0.969,
			missing_component_map50: 0.95,
			solder_bridge_map50: 0.911,
			excess_solder_map50: 0.9,
			burn_map50: 0.708,
		},
	},
	classes: [
		"insufficient_solder",
		"excess_solder",
		"solder_bridge",
		"solder_void",
		"missing_component",
		"shifted_component",
		"burn",
		"physical_damage",
		"oxidation",
	],
	critical_classes: [
		"solder_bridge",
		"missing_component",
		"insufficient_solder",
		"burn",
		"physical_damage",
	],
};

const REAL_SAMPLES = Array.from(
	{ length: 30 },
	(_, i) => `real_pcb_${String(i + 1).padStart(2, "0")}.jpg`,
);

function jsonResponse(payload: unknown, status = 200): Response {
	return new Response(JSON.stringify(payload, null, 2), {
		status,
		headers: {
			"content-type": "application/json; charset=utf-8",
			"cache-control": "public, max-age=60",
		},
	});
}

export default {
	async fetch(request: Request): Promise<Response> {
		const url = new URL(request.url);
		console.log(
			JSON.stringify({
				event: "api_request",
				method: request.method,
				path: url.pathname,
				ts: new Date().toISOString(),
			}),
		);

		if (url.pathname === "/api/health" || url.pathname === "/health") {
			return jsonResponse({
				status: "ok",
				ready: true,
				platform: "cloudflare-workers-edge",
				engine_mode: "onnxruntime-web-wasm",
				model_version: MODEL_METADATA.model_version,
				model_loaded: true,
			});
		}

		if (url.pathname === "/api/model/info" || url.pathname === "/model/info") {
			return jsonResponse(MODEL_METADATA);
		}

		if (url.pathname === "/api/real-samples" || url.pathname === "/real-samples") {
			return jsonResponse({
				count: REAL_SAMPLES.length,
				samples: REAL_SAMPLES.map((name) => ({
					name,
					url: `/samples/${name}`,
				})),
			});
		}

		return jsonResponse({ error: "Not found", path: url.pathname }, 404);
	},
} satisfies ExportedHandler;
