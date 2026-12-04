// k6 load test through the gateway: `make loadtest` (or `docker compose --profile loadtest run --rm k6`).
// Mix: 70% repeated questions (cache hits), 30% unique ones (full pipeline). Uses the ci consumer
// (50 req/s limit in Kong), so the gateway limit is part of what is measured.
import http from "k6/http";
import { check } from "k6";

const BASE = __ENV.GATEWAY_URL || "http://localhost:8000";
const KEY = __ENV.API_KEY || "ci-key";
const QUESTIONS = [
  "What was Acme Corp's restated third-quarter revenue?",
  "How long did the Brightline Cloud outage last?",
  "Why did Northwind and Helio abandon their merger?",
  "How many Terra SUVs is Vexa Motors recalling?",
  "What is the Bank of Veloria policy rate after the November meeting?",
];

export const options = {
  scenarios: {
    ramp: {
      executor: "ramping-arrival-rate",
      startRate: 5, timeUnit: "1s", preAllocatedVUs: 20, maxVUs: 60,
      stages: [
        { duration: "20s", target: 20 },
        { duration: "40s", target: 40 },
        { duration: "20s", target: 40 },
      ],
    },
  },
  thresholds: {
    "http_req_failed{expected:yes}": ["rate<0.01"],
    "http_req_duration{expected:yes}": ["p(95)<500"],
  },
};

export default function () {
  const unique = Math.random() < 0.3;
  const q = QUESTIONS[Math.floor(Math.random() * QUESTIONS.length)] + (unique ? ` (${__VU}-${__ITER})` : "");
  const res = http.post(`${BASE}/v1/ask`, JSON.stringify({ question: q }), {
    headers: { "content-type": "application/json", apikey: KEY },
    tags: { expected: "yes" },
    responseCallback: http.expectedStatuses(200, 429),
  });
  check(res, {
    "200 or rate limited": (r) => r.status === 200 || r.status === 429,
    "has mode": (r) => r.status !== 200 || JSON.parse(r.body).mode !== undefined,
  });
}
