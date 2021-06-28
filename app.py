"""
small Flask app. exposes:
  GET  /         -> chat widget
  POST /chat     -> JSON in, JSON out
"""
import os
import logging

from flask import Flask, request, jsonify, render_template


def create_app(service=None):
    app = Flask(__name__, template_folder="templates", static_folder="static")
    logging.basicConfig(level=logging.INFO)

    # lazy load so tests can mock the service
    _svc = {"obj": service}

    def get_svc():
        if _svc["obj"] is None:
            from src.api import get_default_service
            _svc["obj"] = get_default_service()
        return _svc["obj"]

    @app.route("/", methods=["GET"])
    def index():
        return render_template("chat.html")

    @app.route("/chat", methods=["POST"])
    def chat():
        body = request.get_json(force=True, silent=True) or {}
        msg = (body.get("message") or "").strip()
        if not msg:
            return jsonify({"error": "empty message"}), 400
        beam = int(body.get("beam") or 5)
        try:
            reply = get_svc().reply(msg, beam=beam)
        except Exception as e:
            app.logger.exception("inference failed")
            return jsonify({"error": str(e)}), 500
        return jsonify({"reply": reply})

    @app.route("/health", methods=["GET"])
    def health():
        # report whether the model is loaded already; cheap check
        loaded = _svc["obj"] is not None
        return jsonify({"status": "ok", "model_loaded": loaded})

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
