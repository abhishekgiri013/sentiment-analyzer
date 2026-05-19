import { useState } from "react";
import axios from "axios";

const API_URL = "http://localhost:5000";

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const analyze = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      // POST request to Flask API
      const res = await axios.post(`${API_URL}/predict`, { text });
      setResult(res.data);
    } catch (err) {
      setError("Could not connect to server. Is Flask running?");
    } finally {
      setLoading(false);
    }
  };

  const isPositive = result?.sentiment === "positive";

  return (
    <div className="min-h-screen bg-gray-50 flex items-center justify-center p-6">
      <div className="w-full max-w-xl bg-white rounded-2xl shadow-sm border border-gray-200 p-8">

        {/* Header */}
        <h1 className="text-2xl font-semibold text-gray-800 mb-1">
          Sentiment Analyzer
        </h1>
        <p className="text-gray-500 text-sm mb-6">
          Paste a review or any text — the AI will classify it
        </p>

        {/* Text input */}
        <textarea
          className="w-full h-36 p-4 border border-gray-200 rounded-xl text-sm
                     resize-none focus:outline-none focus:ring-2 focus:ring-blue-100"
          placeholder="e.g. The movie was absolutely fantastic! I loved every minute of it."
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        {/* Analyze button */}
        <button
          onClick={analyze}
          disabled={loading || !text.trim()}
          className="w-full mt-4 py-3 bg-blue-600 text-white rounded-xl font-medium
                     hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed
                     transition-colors text-sm"
        >
          {loading ? "Analyzing..." : "Analyze Sentiment"}
        </button>

        {/* Error */}
        {error && (
          <div className="mt-4 p-4 bg-red-50 border border-red-100 rounded-xl text-red-600 text-sm">
            {error}
          </div>
        )}

        {/* Result card */}
        {result && (
          <div className={`mt-6 p-5 rounded-xl border ${
            isPositive
              ? "bg-green-50 border-green-100"
              : "bg-red-50 border-red-100"
          }`}>
            <div className="flex items-center justify-between">
              <div>
                <p className="text-xs text-gray-500 mb-1">Sentiment detected</p>
                <p className={`text-xl font-semibold ${
                  isPositive ? "text-green-700" : "text-red-700"
                }`}>
                  {result.label}
                </p>
              </div>
              <div className="text-right">
                <p className="text-xs text-gray-500 mb-1">Confidence</p>
                <p className={`text-xl font-semibold ${
                  isPositive ? "text-green-700" : "text-red-700"
                }`}>
                  {result.confidence}%
                </p>
              </div>
            </div>

            {/* Confidence bar */}
            <div className="mt-4 h-2 bg-gray-100 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${
                  isPositive ? "bg-green-500" : "bg-red-400"
                }`}
                style={{ width: `${result.confidence}%` }}
              />
            </div>
          </div>
        )}

      </div>
    </div>
  );
}