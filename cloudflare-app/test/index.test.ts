import { SELF } from "cloudflare:test";
import { expect, it } from "vite-plus/test";

// The Worker provides the metadata. Vite serves the HTML and images as static assets.
it("lists the 30 sample boards in the order shown in the inspector", async () => {
	const response = await SELF.fetch("https://example.com/api/real-samples");
	expect(response.status).toBe(200);
	const expected = Array.from({ length: 30 }, (_, i) => {
		const name = `real_pcb_${String(i + 1).padStart(2, "0")}.jpg`;
		return { name, url: `/samples/${name}` };
	});
	expect(await response.json()).toEqual({ count: expected.length, samples: expected });
});

it("provides the model, defect classes and thresholds used by the UI", async () => {
	const response = await SELF.fetch("https://example.com/api/model/info");
	expect(response.status).toBe(200);
	const model = await response.json<{ classes: string[] }>();
	expect(model).toMatchObject({
		model_url: "/models/yolo26s_int8.onnx",
		conf_threshold: 0.3,
		iou_threshold: 0.45,
	});
	expect(model.classes).toHaveLength(9);
});
