import { app } from "/scripts/app.js";

app.registerExtension({
  name: "ComfyUI.QwenTeleStyle.NodeSize",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "Qwen TeleStyle Apply") {
      return;
    }

    const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      this.setSize([275, 350]);
      return result;
    };
  },
});
