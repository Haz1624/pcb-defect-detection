const MODEL_METADATA = {
	model_version: "3.0.0-real-solder-5k",
	architecture: "YOLO11n",
	model_url: "/models/best_fp32.onnx",
	model_size_mb: 10.18,
	input_size: 640,
	conf_threshold: 0.3,
	iou_threshold: 0.45,
	runtime: "Cloudflare Workers + ONNX Runtime Web (WASM SIMD)",
	dataset: {
		source: "huggingface:ParsaVictor/pcb-solder-defect-detection",
		total_images: 5209,
		total_defects: 14101,
		val_map50: 0.711,
		val_recall: 0.71,
		highlights: {
			insufficient_solder_map50: 0.974,
			missing_component_map50: 0.915,
			solder_bridge_map50: 0.879,
			excess_solder_map50: 0.837,
			shifted_component_map50: 0.828,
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

const REAL_SAMPLES = [
	"real_pcb_01.jpg",
	"real_pcb_02.jpg",
	"real_pcb_03.jpg",
	"real_pcb_04.jpg",
	"real_pcb_05.jpg",
	"real_pcb_06.jpg",
];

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
