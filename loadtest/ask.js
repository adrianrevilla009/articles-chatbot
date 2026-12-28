// k6 load test through the gateway: `make loadtest` (or `docker compose --profile loadtest run --rm k6`).
//   ramp       REST questions, 70% repeated (cache hits), 30% unique (full pipeline). Uses the ci consumer
//              (50 req/s limit in Kong), so the gateway limit is part of what is measured.
//   streaming  WebSocket questions, always unique, for the time to first token.
// SMOKE=1 runs a 30 s version for CI. The limits are those of docs/EVALUATION.md; with the mock models
// they check our own overhead, with real models they check the whole system.
import http from "k6/http";
import ws from "k6/ws";
import { check } from "k6";
import { Rate, Trend } from "k6/metrics";

const BASE = __ENV.GATEWAY_URL || "http://localhost:8000";
const KEY = __ENV.API_KEY || "ci-key";
const SMOKE = __ENV.SMOKE === "1";
const QUESTIONS = [
  "What was Acme Corp's restated third-quarter revenue?",
  "How long did the Brightline Cloud outage last?",
  "Why did Northwind and Helio abandon their merger?",
  "How many Terra SUVs is Vexa Motors recalling?",
  "What is the Bank of Veloria policy rate after the November meeting?",
];

const ttft = new Trend("ask_first_token", true);
const streamed = new Rate("ask_stream_ok");

export const options = {
  scenarios: {
    ramp: {
      executor: "ramping-arrival-rate",
      startRate: 5, timeUnit: "1s", preAllocatedVUs: 20, maxVUs: 60,
      stages: SMOKE
        ? [{ duration: "10s", target: 15 }, { duration: "20s", target: 15 }]
        : [{ duration: "20s", target: 20 }, { duration: "40s", target: 40 }, { duration: "20s", target: 40 }],
    },
    streaming: {
      executor: "constant-arrival-rate", exec: "stream",
      rate: 2, timeUnit: "1s", duration: SMOKE ? "30s" : "80s", preAllocatedVUs: 5, maxVUs: 30,
    },
  },
  thresholds: {
    "http_req_failed{expected:yes}": ["rate<0.01"],
    "http_req_duration{expected:yes}": ["p(50)<3000", "p(95)<6000"],
    ask_first_token: ["p(95)<1500"],
    ask_stream_ok: ["rate>0.99"],
  },
};

function pick() {
  return QUESTIONS[Math.floor(Math.random() * QUESTIONS.length)];
}

export default function () {
  const q = pick() + (Math.random() < 0.3 ? ` (${__VU}-${__ITER})` : "");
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

export function stream() {
  let finished = false;
  ws.connect(`${BASE.replace("http", "ws")}/v1/ws/ask?apikey=${KEY}`, {}, (socket) => {
    let sent = 0;
    let first = true;
    socket.on("open", () => {
      sent = Date.now();
      socket.send(JSON.stringify({ question: `${pick()} (s${__VU}-${__ITER})` }));
    });
    socket.on("message", (data) => {
      const event = JSON.parse(data);
      if (event.type === "token" && first) {
        first = false;
        ttft.add(Date.now() - sent);
      }
      if (event.type === "final" || event.type === "error") {
        finished = event.type === "final";
        socket.close();
      }
    });
    socket.setTimeout(() => socket.close(), 30000);
  });
  streamed.add(finished);
}
