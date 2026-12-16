"""PrepVision AI — Single-File Standalone Backend Server.

Contains the complete question bank, SQLite persistence layer, authentication,
all 6 interview readiness modules (including OpenCV webcam analysis), REST API,
CORS headers, and Bearer token support for file:// frontend usage.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np
from flask import (
    Blueprint,
    Flask,
    Response,
    current_app,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
TOKEN_SALT = "prepvision-standalone-auth"
TOKEN_MAX_AGE_SECONDS = 60 * 60 * 24 * 7


# ==============================================================================
# 1. Question Bank & Domain Catalog
# ==============================================================================

DOMAINS: dict[str, dict[str, Any]] = {
    "software_engineering": {
        "id": "software_engineering",
        "name": "Software Engineering",
        "tagline": "Algorithms, system design, APIs, concurrency & engineering leadership",
        "roles": ["Backend Engineer", "Full-Stack Developer", "Systems Engineer"],
        "core_pillars": ["Data Structures", "System Design", "Clean Architecture", "Debugging"],
    },
    "data_science_ai": {
        "id": "data_science_ai",
        "name": "Data Science & AI",
        "tagline": "ML modeling, statistics, LLMs, feature engineering & experimentation",
        "roles": ["ML Engineer", "Data Scientist", "Applied AI Engineer"],
        "core_pillars": ["Statistics", "Machine Learning", "LLM Systems", "Experimentation"],
    },
    "cloud_devops": {
        "id": "cloud_devops",
        "name": "Cloud & DevOps",
        "tagline": "Kubernetes, CI/CD, observability, IaC, networking & SRE reliability",
        "roles": ["Site Reliability Engineer", "Cloud Architect", "DevOps Engineer"],
        "core_pillars": ["Kubernetes", "CI/CD", "Observability", "Incident Response"],
    },
    "cybersecurity": {
        "id": "cybersecurity",
        "name": "Cybersecurity",
        "tagline": "Threat modeling, AppSec, IAM, cryptography & incident triage",
        "roles": ["Security Engineer", "AppSec Analyst", "SOC Lead"],
        "core_pillars": ["OWASP & AppSec", "IAM & Zero Trust", "Cryptography", "Threat Triage"],
    },
    "product_management": {
        "id": "product_management",
        "name": "Product Management",
        "tagline": "Product sense, prioritization, metrics, GTM & stakeholder alignment",
        "roles": ["Product Manager", "Technical PM", "Growth PM"],
        "core_pillars": ["Product Sense", "North Star Metrics", "Prioritization", "Execution"],
    },
    "finance_analytics": {
        "id": "finance_analytics",
        "name": "Finance & Business Analytics",
        "tagline": "Unit economics, SQL/BI modeling, forecasting & executive storytelling",
        "roles": ["Business Analyst", "Financial Analyst", "Analytics Lead"],
        "core_pillars": ["Unit Economics", "Forecasting", "Data Interpretation", "Stakeholder Comms"],
    },
}


APTITUDE_QUESTIONS: list[dict[str, Any]] = [
    # Software Engineering
    {
        "id": "apt_swe_1",
        "domain": "software_engineering",
        "category": "quantitative",
        "difficulty": "medium",
        "prompt": "An API endpoint processes 450 requests/second on 3 identical worker nodes at 75% CPU utilization. Assuming linear scaling, how many worker nodes are needed to handle 1,200 requests/second while keeping CPU utilization at or below 80%?",
        "options": ["6 nodes", "7 nodes", "8 nodes", "9 nodes"],
        "correct_index": 2,
        "explanation": "At 100% capacity, 1 node handles 450 / (3 * 0.75) = 200 req/s. At 80% target cap, 1 node handles 160 req/s. 1,200 / 160 = 7.5, so 8 nodes are required.",
    },
    {
        "id": "apt_swe_2",
        "domain": "software_engineering",
        "category": "logical",
        "difficulty": "medium",
        "prompt": "Four microservices (Auth, Billing, Catalog, Search) deploy sequentially. Auth must deploy before Billing. Search cannot deploy last. Catalog must deploy immediately after Auth. Which order is valid?",
        "options": [
            "Auth, Catalog, Search, Billing",
            "Auth, Search, Catalog, Billing",
            "Catalog, Auth, Search, Billing",
            "Auth, Catalog, Billing, Search",
        ],
        "correct_index": 0,
        "explanation": "Catalog must immediately follow Auth (Auth -> Catalog). Search cannot be last, leaving Billing last: Auth, Catalog, Search, Billing.",
    },
    {
        "id": "apt_swe_3",
        "domain": "software_engineering",
        "category": "data_interpretation",
        "difficulty": "medium",
        "prompt": "A cache reduces database read latency from 120 ms to 8 ms on cache hits. If the cache hit rate is 85%, what is the expected average read latency?",
        "options": ["24.8 ms", "18.0 ms", "31.2 ms", "14.4 ms"],
        "correct_index": 0,
        "explanation": "Expected latency = 0.85 * 8 ms + 0.15 * 120 ms = 6.8 + 18.0 = 24.8 ms.",
    },
    {
        "id": "apt_swe_4",
        "domain": "software_engineering",
        "category": "verbal",
        "difficulty": "easy",
        "prompt": "Which statement best reflects idempotency in distributed APIs?",
        "options": [
            "Multiple identical requests produce the same server state as a single request.",
            "Every request is encrypted using a one-time session key.",
            "Requests are guaranteed to execute in under 10 milliseconds.",
            "Each retry creates a distinct audit record with a new primary entity.",
        ],
        "correct_index": 0,
        "explanation": "Idempotency guarantees that repeating the same operation yields the same resulting state without unintended side effects.",
    },
    # Data Science & AI
    {
        "id": "apt_ds_1",
        "domain": "data_science_ai",
        "category": "quantitative",
        "difficulty": "medium",
        "prompt": "A fraud classifier has 90% sensitivity (recall) and 95% specificity on a dataset where 2% of transactions are fraudulent. Out of 10,000 transactions, approximately how many false positives occur?",
        "options": ["180", "490", "500", "980"],
        "correct_index": 1,
        "explanation": "Non-fraud transactions = 9,800. False positive rate = 1 - 0.95 = 5%. False positives = 9,800 * 0.05 = 490.",
    },
    {
        "id": "apt_ds_2",
        "domain": "data_science_ai",
        "category": "logical",
        "difficulty": "medium",
        "prompt": "If adding 50 new features raises training accuracy from 88% to 99% while validation accuracy drops from 86% to 77%, which diagnosis is most consistent?",
        "options": [
            "High variance (overfitting) caused by excess model complexity",
            "High bias (underfitting) due to insufficient capacity",
            "Data leakage in the validation split boosting validation error",
            "Gradient vanishing preventing convergence on training data",
        ],
        "correct_index": 0,
        "explanation": "Near-perfect training performance paired with degrading validation performance is classic overfitting (high variance).",
    },
    {
        "id": "apt_ds_3",
        "domain": "data_science_ai",
        "category": "data_interpretation",
        "difficulty": "medium",
        "prompt": "An A/B test runs with Control conversion 4.0% (n=5,000) and Treatment conversion 4.6% (n=5,000). How many additional conversions did Treatment generate?",
        "options": ["20", "30", "60", "230"],
        "correct_index": 1,
        "explanation": "Control conversions = 5,000 * 0.04 = 200. Treatment conversions = 5,000 * 0.046 = 230. Difference = 30.",
    },
    {
        "id": "apt_ds_4",
        "domain": "data_science_ai",
        "category": "verbal",
        "difficulty": "easy",
        "prompt": "In statistical hypothesis testing, what does a p-value of 0.03 strictly represent?",
        "options": [
            "Probability of observing data at least as extreme assuming the null hypothesis is true",
            "Probability that the null hypothesis itself is false (97% true)",
            "Percentage of variance explained by the predictive features",
            "Expected lift in business revenue after model deployment",
        ],
        "correct_index": 0,
        "explanation": "A p-value is P(data >= observed | H0 is true), not P(H0 is true | data).",
    },
    # Cloud & DevOps
    {
        "id": "apt_cloud_1",
        "domain": "cloud_devops",
        "category": "quantitative",
        "difficulty": "medium",
        "prompt": "A service commits to 99.95% monthly availability (30 days = 43,200 minutes). What is the maximum allowed downtime error budget per month?",
        "options": ["4.32 minutes", "21.6 minutes", "43.2 minutes", "10.8 minutes"],
        "correct_index": 1,
        "explanation": "Downtime budget = (1 - 0.9995) * 43,200 = 0.0005 * 43,200 = 21.6 minutes.",
    },
    {
        "id": "apt_cloud_2",
        "domain": "cloud_devops",
        "category": "logical",
        "difficulty": "medium",
        "prompt": "During a canary rollout, pod restarts spike only in Region B after a ConfigMap update. Region A is healthy. Which root-cause hypothesis should be checked first?",
        "options": [
            "Region-specific environment config, secret, or dependency mismatch in Region B",
            "Global DNS registrar expiration across all regions",
            "Base container image syntax error affecting every architecture",
            "Developer IDE formatting mismatch before git commit",
        ],
        "correct_index": 0,
        "explanation": "Regional isolation of failures immediately after a ConfigMap change points to Region B-specific configuration or dependency differences.",
    },
    {
        "id": "apt_cloud_3",
        "domain": "cloud_devops",
        "category": "data_interpretation",
        "difficulty": "easy",
        "prompt": "A CI/CD pipeline runs Build (4 min), Unit Tests (6 min) and Security Scan (5 min) in parallel after Build, followed by Deploy (3 min). What is the minimum total pipeline duration?",
        "options": ["13 minutes", "15 minutes", "18 minutes", "10 minutes"],
        "correct_index": 0,
        "explanation": "Build (4) + max(Unit Tests 6, Security Scan 5) + Deploy (3) = 4 + 6 + 3 = 13 minutes.",
    },
    {
        "id": "apt_cloud_4",
        "domain": "cloud_devops",
        "category": "verbal",
        "difficulty": "easy",
        "prompt": "What distinguishes a Kubernetes Readiness Probe from a Liveness Probe?",
        "options": [
            "Readiness controls traffic routing to the pod; Liveness triggers container restart when unhealthy.",
            "Readiness restarts the node VM; Liveness scales replicas horizontally.",
            "Readiness checks disk encryption; Liveness validates YAML syntax.",
            "They are aliases for the exact same kubelet action.",
        ],
        "correct_index": 0,
        "explanation": "Failing readiness removes the pod from Service endpoints; failing liveness restarts the container.",
    },
    # Cybersecurity
    {
        "id": "apt_sec_1",
        "domain": "cybersecurity",
        "category": "quantitative",
        "difficulty": "medium",
        "prompt": "A SOC team receives 2,000 alerts/day. Automated triage filters out 75% as benign, and analysts investigate 40% of the remaining alerts in depth. How many alerts get deep investigation daily?",
        "options": ["150", "200", "300", "500"],
        "correct_index": 1,
        "explanation": "Remaining after filter = 2,000 * 0.25 = 500. Deep investigation = 500 * 0.40 = 200 alerts.",
    },
    {
        "id": "apt_sec_2",
        "domain": "cybersecurity",
        "category": "logical",
        "difficulty": "medium",
        "prompt": "An attacker exploits an unauthenticated SSRF endpoint to query cloud instance metadata and obtain temporary IAM credentials. Which defense breaks this chain earliest?",
        "options": [
            "Strict URL allowlisting plus IMDSv2 hop-limit / token requirement",
            "Changing password complexity rules for admin UI accounts",
            "Enabling HTTP gzip compression on reverse proxy responses",
            "Adding a static copyright notice in response headers",
        ],
        "correct_index": 0,
        "explanation": "Preventing arbitrary outbound requests (allowlisting) and requiring IMDSv2 session tokens stops metadata credential theft.",
    },
    {
        "id": "apt_sec_3",
        "domain": "cybersecurity",
        "category": "data_interpretation",
        "difficulty": "medium",
        "prompt": "A pentest finds 2 Critical (weight 10), 5 High (weight 5), and 8 Medium (weight 2) findings. After fixing 1 Critical and 3 High findings, by what percentage did total weighted risk score drop?",
        "options": ["41.0%", "35.5%", "50.0%", "28.0%"],
        "correct_index": 0,
        "explanation": "Initial = 2*10 + 5*5 + 8*2 = 20 + 25 + 16 = 61. Fixed = 1*10 + 3*5 = 25. Reduction = 25 / 61 = 40.98% (~41.0%).",
    },
    {
        "id": "apt_sec_4",
        "domain": "cybersecurity",
        "category": "verbal",
        "difficulty": "easy",
        "prompt": "Which property does an HMAC guarantee that a plain SHA-256 hash alone does not?",
        "options": [
            "Message authenticity and integrity using a shared secret key",
            "Reversible encryption of confidential payload fields",
            "Automatic key rotation without server coordination",
            "Zero-knowledge proof of user age",
        ],
        "correct_index": 0,
        "explanation": "HMAC incorporates a secret key so only holders of the key can produce or verify the authentication tag.",
    },
    # Product Management
    {
        "id": "apt_pm_1",
        "domain": "product_management",
        "category": "quantitative",
        "difficulty": "medium",
        "prompt": "An onboarding funnel has 10,000 signups: 60% verify email, 50% of verified users complete profile setup, and 25% of those activate a paid trial. How many paid trials start?",
        "options": ["750", "1,250", "1,500", "3,000"],
        "correct_index": 0,
        "explanation": "10,000 * 0.60 * 0.50 * 0.25 = 6,000 * 0.50 * 0.25 = 3,000 * 0.25 = 750.",
    },
    {
        "id": "apt_pm_2",
        "domain": "product_management",
        "category": "logical",
        "difficulty": "medium",
        "prompt": "Feature A has Reach=8,000, Impact=2, Confidence=80%, Effort=4 person-months. Feature B has Reach=4,000, Impact=3, Confidence=100%, Effort=2 person-months. Which scores higher on RICE?",
        "options": ["Feature B (6,000 vs 3,200)", "Feature A (6,400 vs 6,000)", "They tie at 4,800", "Feature A (3,200 vs 2,000)"],
        "correct_index": 0,
        "explanation": "RICE(A) = (8000 * 2 * 0.8) / 4 = 3,200. RICE(B) = (4000 * 3 * 1.0) / 2 = 6,000.",
    },
    {
        "id": "apt_pm_3",
        "domain": "product_management",
        "category": "data_interpretation",
        "difficulty": "medium",
        "prompt": "Day-1 retention is 42%, Day-7 is 21%, and Day-30 is 14%. Which funnel transition loses the largest absolute share of the original cohort?",
        "options": [
            "Signup to Day-1 (58 percentage points lost)",
            "Day-1 to Day-7 (21 percentage points lost)",
            "Day-7 to Day-30 (7 percentage points lost)",
            "Day-30 to Day-60 (14 percentage points lost)",
        ],
        "correct_index": 0,
        "explanation": "100% -> 42% loses 58% of the starting cohort, far larger than 21% (D1->D7) or 7% (D7->D30).",
    },
    {
        "id": "apt_pm_4",
        "domain": "product_management",
        "category": "verbal",
        "difficulty": "easy",
        "prompt": "Why do mature product teams pair a North Star Metric with guardrail metrics?",
        "options": [
            "To ensure growth on the primary goal does not silently degrade quality, trust, or margins",
            "To double the number of OKRs assigned to each engineer",
            "To eliminate the need for qualitative user interviews",
            "To replace engineering velocity estimates with revenue forecasts",
        ],
        "correct_index": 0,
        "explanation": "Guardrail metrics protect against gaming or unintended side effects (e.g., latency, churn, support tickets) while chasing the North Star.",
    },
    # Finance & Business Analytics
    {
        "id": "apt_fin_1",
        "domain": "finance_analytics",
        "category": "quantitative",
        "difficulty": "medium",
        "prompt": "A SaaS customer pays $200/month with an 80% gross margin and 4% monthly churn. What is the estimated Customer Lifetime Value (LTV)?",
        "options": ["$4,000", "$5,000", "$3,200", "$2,500"],
        "correct_index": 0,
        "explanation": "Monthly gross profit = $200 * 0.80 = $160. Expected lifetime = 1 / 0.04 = 25 months. LTV = $160 * 25 = $4,000.",
    },
    {
        
        "id": "apt_fin_2",
        "domain": "finance_analytics",
        "category": "logical",
        "difficulty": "medium",
        "prompt": "Revenue grew 18% YoY while Gross Margin fell from 70% to 60% and Operating Expenses stayed flat. Which conclusion holds?",
        "options": [
            "Cost of Goods Sold (COGS) grew faster than revenue, compressing unit gross profit",
            "Fixed overhead caused the entire gross margin decline",
            "Net profit margin must have increased by 10 percentage points",
            "Customer acquisition cost dropped to zero",
        ],
        "correct_index": 0,
        "explanation": "Gross Margin = (Revenue - COGS) / Revenue. A drop from 70% to 60% means COGS rose from 30% to 40% of revenue.",
    },
    {
        "id": "apt_fin_3",
        "domain": "finance_analytics",
        "category": "data_interpretation",
        "difficulty": "medium",
        "prompt": "Cohort A ($120k ARR) expands 15% and churns 5%. Cohort B ($80k ARR) expands 5% and churns 10%. What is the blended Net Revenue Retention (NRR) across both cohorts?",
        "options": ["104%", "108%", "100%", "112%"],
        "correct_index": 0,
        "explanation": "Cohort A end = 120k * 1.10 = 132k. Cohort B end = 80k * 0.95 = 76k. Total end = 208k / 200k = 104%.",
    },
    {
        "id": "apt_fin_4",
        "domain": "finance_analytics",
        "category": "verbal",
        "difficulty": "easy",
        "prompt": "Why is median often preferred over mean when reporting customer order value or latency?",
        "options": [
            "Median is robust against extreme outliers and heavily skewed distributions.",
            "Median always equals the mode for any numeric dataset.",
            "Median requires no sorting or ranking of observations.",
            "Median maximizes the influence of top-1% whale accounts.",
        ],
        "correct_index": 0,
        "explanation": "Outliers pull the arithmetic mean sharply, whereas the median reflects the typical central observation.",
    },
]


TECHNICAL_CHALLENGES: list[dict[str, Any]] = [
    # Software Engineering
    {
        "id": "tech_swe_1",
        "domain": "software_engineering",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "Distributed Rate Limiting",
        "prompt": "How would you design a distributed rate limiter (e.g., 100 requests/minute per user) across multiple API gateway instances?",
        "expected_concepts": ["redis", "token bucket", "sliding window", "atomic", "lua", "ttl", "race condition", "latency"],
        "sample_answer": "Use a centralized in-memory store like Redis with a Sliding Window Log or Token Bucket algorithm executed atomically via a Lua script (or INCR + EXPIRE). Key by user_id and route, set a TTL to prevent stale keys, and fail-open or use local fallback counters if Redis experiences transient latency.",
    },
    {
        "id": "tech_swe_2",
        "domain": "software_engineering",
        "type": "open_ended",
        "difficulty": "hard",
        "topic": "Database Indexing & Query Tuning",
        "prompt": "A PostgreSQL query filtering on `(tenant_id, status, created_at)` is slow under load. Explain how you diagnose and optimize it.",
        "expected_concepts": ["explain analyze", "composite index", "leftmost", "selectivity", "seq scan", "covering index", "vacuum", "pagination"],
        "sample_answer": "Run EXPLAIN (ANALYZE, BUFFERS) to inspect sequential scans or bad row estimates. Create a composite B-tree index ordered by equality predicates first then range (tenant_id, status, created_at), consider partial or covering indexes (INCLUDE), and use keyset pagination instead of deep OFFSET.",
    },
    {
        "id": "tech_swe_3",
        "domain": "software_engineering",
        "type": "mcq",
        "difficulty": "medium",
        "topic": "Concurrency & Locks",
        "prompt": "Which strategy eliminates deadlocks when two threads must acquire multiple locks A and B?",
        "options": [
            "Enforce a strict global lock acquisition order (e.g., always lock A before B)",
            "Increase thread pool size to 10x CPU cores",
            "Disable transaction isolation levels entirely",
            "Retry immediately in a tight infinite busy-wait loop without backoff",
        ],
        "correct_index": 0,
        "explanation": "Consistent global lock ordering breaks the circular-wait Coffman condition, preventing deadlocks.",
        "expected_concepts": ["lock ordering", "circular wait", "deadlock"],
        "sample_answer": "Enforce a strict global lock acquisition order across all threads to break circular wait.",
    },
    {
        "id": "tech_swe_4",
        "domain": "software_engineering",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "API Caching & Consistency",
        "prompt": "Compare Write-Through vs Cache-Aside (Lazy Loading) strategies and explain how to avoid cache stampedes.",
        "expected_concepts": ["cache-aside", "write-through", "invalidation", "ttl", "jitter", "singleflight", "lock", "stale"],
        "sample_answer": "Cache-Aside populates cache on read miss and offers resilience for sparse reads; Write-Through updates cache and DB together for fresher reads at higher write latency. Mitigate cache stampedes via TTL jitter, request coalescing (singleflight), or probabilistic early expiration.",
    },
    # Data Science & AI
    {
        "id": "tech_ds_1",
        "domain": "data_science_ai",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "RAG & Hallucination Reduction",
        "prompt": "How do you architect a Retrieval-Augmented Generation (RAG) pipeline to minimize hallucinations and measure retrieval quality?",
        "expected_concepts": ["chunking", "hybrid search", "rerank", "grounding", "citations", "precision", "recall", "evaluation"],
        "sample_answer": "Combine semantic dense embeddings with BM25 lexical hybrid search, apply a cross-encoder reranker, tune chunk size/overlap with metadata filtering, enforce citation-grounded prompting, and evaluate with context recall/precision and faithfulness metrics.",
    },
    {
        "id": "tech_ds_2",
        "domain": "data_science_ai",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "Imbalanced Classification",
        "prompt": "You are training a churn or fraud model where positives are only 1% of rows. How do you handle class imbalance and choose metrics?",
        "expected_concepts": ["precision-recall", "pr-auc", "f1", "class weight", "calibration", "threshold", "smote", "stratified"],
        "sample_answer": "Avoid raw accuracy; optimize PR-AUC, F1, or business cost curves. Use stratified splits, class_weight adjustments or focal loss, tune decision thresholds on validation data, and verify probability calibration before downsampling or SMOTE.",
    },
    {
        "id": "tech_ds_3",
        "domain": "data_science_ai",
        "type": "mcq",
        "difficulty": "medium",
        "topic": "Regularization",
        "prompt": "Why does L1 (Lasso) regression produce sparse feature weights compared to L2 (Ridge)?",
        "options": [
            "The L1 diamond constraint geometry intersects axes at corners, driving weak coefficients to exact zero.",
            "L1 squares all weights so large parameters vanish automatically.",
            "L1 removes bias terms from the loss function.",
            "L2 cannot be solved with gradient descent.",
        ],
        "correct_index": 0,
        "explanation": "L1 penalty |w| has constant subgradient magnitude near zero, pushing unimportant weights to exact zero for feature selection.",
        "expected_concepts": ["l1", "sparsity", "feature selection"],
        "sample_answer": "The L1 penalty geometry encourages exact zero coefficients, performing implicit feature selection.",
    },
    {
        "id": "tech_ds_4",
        "domain": "data_science_ai",
        "type": "open_ended",
        "difficulty": "hard",
        "topic": "Production Model Drift",
        "prompt": "How do you detect and respond to data drift and concept drift in a deployed ML model?",
        "expected_concepts": ["psi", "kl divergence", "feature distribution", "ground truth", "retrain", "monitoring", "shadow", "rollback"],
        "sample_answer": "Track input feature distribution shifts using PSI, KS tests, or KL divergence alongside prediction score drift. Monitor delayed ground-truth labels for concept drift, trigger automated alerts, validate retrained models in shadow mode, and keep fast rollback paths.",
    },
    # Cloud & DevOps
    {
        "id": "tech_cloud_1",
        "domain": "cloud_devops",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "Zero-Downtime Deployments",
        "prompt": "Explain Blue-Green vs Canary deployments in Kubernetes and how you handle database schema migrations safely.",
        "expected_concepts": ["blue-green", "canary", "rollback", "backward compatible", "expand-contract", "health check", "traffic split"],
        "sample_answer": "Blue-Green switches 100% traffic between two identical environments for instant rollback; Canary gradually shifts a small percentage (e.g., 5%->25%->100%) while watching error/latency SLOs. Run expand-and-contract backward-compatible DB migrations so old and new code run safely side by side.",
    },
    {
        "id": "tech_cloud_2",
        "domain": "cloud_devops",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "Observability & Incident Triage",
        "prompt": "A payment service experiences elevated p99 latency without CPU saturation. Walk through your observability debugging approach.",
        "expected_concepts": ["traces", "opentelemetry", "downstream", "connection pool", "lock", "logs", "saturation", "metrics"],
        "sample_answer": "Inspect distributed traces (OpenTelemetry) to isolate which span dominates p99—often downstream DB locks, external API timeouts, or thread/connection pool exhaustion. Correlate trace IDs with structured logs and check queue depth, GC pauses, and network packet drops.",
    },
    {
        "id": "tech_cloud_3",
        "domain": "cloud_devops",
        "type": "mcq",
        "difficulty": "easy",
        "topic": "Infrastructure as Code",
        "prompt": "What is the primary purpose of remote state locking in Terraform?",
        "options": [
            "Prevent concurrent applies from corrupting infrastructure state",
            "Encrypt container images at runtime inside pods",
            "Automatically scale EC2 instances during traffic spikes",
            "Bypass IAM permissions during CI/CD runs",
        ],
        "correct_index": 0,
        "explanation": "State locking ensures only one Terraform operation modifies shared remote state at a time.",
        "expected_concepts": ["state lock", "concurrency", "terraform"],
        "sample_answer": "Remote state locking prevents concurrent runs from racing and corrupting state.",
    },
    {
        "id": "tech_cloud_4",
        "domain": "cloud_devops",
        "type": "open_ended",
        "difficulty": "hard",
        "topic": "Kubernetes Autoscaling",
        "prompt": "How do HPA, VPA, and Cluster Autoscaler interact, and what misconfigurations cause pod thrashing?",
        "expected_concepts": ["hpa", "vpa", "cluster autoscaler", "requests", "limits", "oomkilled", "cooldown", "cpu"],
        "sample_answer": "HPA scales pod replica count from CPU/custom metrics; VPA adjusts container resource requests; Cluster Autoscaler adds/removes nodes when pods are Pending. Avoid running HPA and VPA on the same CPU metric simultaneously, set accurate requests, and tune stabilization windows to avoid thrashing.",
    },
    # Cybersecurity
    {
        "id": "tech_sec_1",
        "domain": "cybersecurity",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "Authentication & JWT Security",
        "prompt": "What are the major security pitfalls when implementing JWT-based authentication, and how do you mitigate them?",
        "expected_concepts": ["alg none", "httponly", "refresh token", "rotation", "expiration", "signature", "csrf", "revocation"],
        "sample_answer": "Enforce explicit allowed signing algorithms (reject alg=none and key confusion), use short-lived access tokens with rotating refresh tokens, store tokens in HttpOnly/Secure/SameSite cookies to mitigate XSS, validate issuer/audience/exp claims, and maintain a revocation list for logout/compromise.",
    },
    {
        "id": "tech_sec_2",
        "domain": "cybersecurity",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "OWASP Injection & XSS",
        "prompt": "Explain the difference between SQL Injection and Stored XSS, and specify concrete defenses for both.",
        "expected_concepts": ["parameterized", "prepared statement", "context-aware encoding", "csp", "sanitize", "least privilege"],
        "sample_answer": "SQLi executes untrusted input in a database query interpreter—prevent it with parameterized queries/prepared statements and least-privilege DB roles. Stored XSS persists malicious scripts rendered to users—prevent it via context-aware output encoding, HTML sanitization, and strict Content-Security-Policy (CSP).",
    },
    {
        "id": "tech_sec_3",
        "domain": "cybersecurity",
        "type": "mcq",
        "difficulty": "medium",
        "topic": "Zero Trust Architecture",
        "prompt": "Which principle is fundamental to Zero Trust network design?",
        "options": [
            "Never trust implicitly by network location; authenticate and authorize every request continuously.",
            "Allow all internal VPC traffic unencrypted once past the perimeter firewall.",
            "Store shared static API keys in source control for internal services.",
            "Disable TLS inside private subnets to save CPU.",
        ],
        "correct_index": 0,
        "explanation": "Zero Trust requires explicit verification, least-privilege access, and mTLS/identity enforcement regardless of network location.",
        "expected_concepts": ["zero trust", "least privilege", "mtls"],
        "sample_answer": "Verify every identity and device explicitly with least privilege regardless of network perimeter.",
    },
    {
        "id": "tech_sec_4",
        "domain": "cybersecurity",
        "type": "open_ended",
        "difficulty": "hard",
        "topic": "Incident Containment",
        "prompt": "A production API key is accidentally leaked in a public repository. Outline your immediate containment and remediation workflow.",
        "expected_concepts": ["revoke", "rotate", "audit logs", "blast radius", "git history", "secret scanning", "alert"],
        "sample_answer": "Immediately revoke and rotate the leaked credential, audit access logs for unauthorized usage during the exposure window, assess blast radius, scrub git history if required while treating exposed secrets as permanently compromised, and enable automated pre-commit/CI secret scanning.",
    },
    # Product Management
    {
        "id": "tech_pm_1",
        "domain": "product_management",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "Product Diagnostic (Metric Drop)",
        "prompt": "Daily Active Users (DAU) for a job-prep mobile app dropped 15% week-over-week. How do you systematically diagnose the cause?",
        "expected_concepts": ["segment", "platform", "funnel", "logging", "release", "seasonality", "retention", "acquisition"],
        "sample_answer": "First verify telemetry/logging integrity. Then segment the drop by platform (iOS/Android/Web), geography, user tenure (new vs returning), and funnel step. Correlate against recent releases, outages, competitor promos, or seasonality before proposing targeted fixes.",
    },
    {
        "id": "tech_pm_2",
        "domain": "product_management",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "0-to-1 Feature Prioritization",
        "prompt": "How would you design and prioritize an AI resume-feedback feature when engineering bandwidth only allows an MVP in 3 weeks?",
        "expected_concepts": ["user segment", "pain point", "mvp", "success metric", "tradeoff", "guardrail", "iteration"],
        "sample_answer": "Identify the highest-friction segment (e.g., early-career applicants), define one core job-to-be-done (targeted ATS/role gap score + top 3 edits), scope out complex auto-rewriting for v1, instrument activation and repeat-edit metrics, and validate quality with human-reviewed benchmarks.",
    },
    {
        "id": "tech_pm_3",
        "domain": "product_management",
        "type": "mcq",
        "difficulty": "easy",
        "topic": "Experimentation",
        "prompt": "When should a PM run a painted-door / fake-door test?",
        "options": [
            "To measure genuine user demand before investing heavy engineering effort in building the full feature",
            "To migrate a production database schema without downtime",
            "To bypass legal privacy disclosures during onboarding",
            "To replace post-launch reliability monitoring",
        ],
        "correct_index": 0,
        "explanation": "Painted-door tests gauge real click-through/intent at minimal engineering cost prior to full buildout.",
        "expected_concepts": ["demand validation", "mvp", "experiment"],
        "sample_answer": "Measure real user intent before committing full engineering build effort.",
    },
    {
        "id": "tech_pm_4",
        "domain": "product_management",
        "type": "open_ended",
        "difficulty": "hard",
        "topic": "Marketplace / Two-Sided Metrics",
        "prompt": "What metrics would you track for a two-sided mock-interview mentoring marketplace, and how do you balance supply vs demand?",
        "expected_concepts": ["liquidity", "match rate", "time to book", "repeat", "supply", "demand", "quality", "take rate"],
        "sample_answer": "Track marketplace liquidity (session fill rate, time-to-match), quality (CSAT/NPS, mentor no-show rate), and repeat bookings. Use geographic/domain clustering to balance mentor supply with candidate demand and incentivize off-peak availability.",
    },
    # Finance & Business Analytics
    {
        "id": "tech_fin_1",
        "domain": "finance_analytics",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "SQL & Cohort Retention Analysis",
        "prompt": "How would you structure a SQL query to compute monthly cohort retention from a `subscriptions` or `orders` table?",
        "expected_concepts": ["cte", "date_trunc", "min", "join", "cohort", "distinct", "window", "percentage"],
        "sample_answer": "Use a CTE to find each user's first activity month (MIN(DATE_TRUNC('month', event_date))) as cohort_month, join back to activity months to calculate month_offset, count DISTINCT user_id per (cohort_month, month_offset), and divide by cohort size at offset 0.",
    },
    {
        "id": "tech_fin_2",
        "domain": "finance_analytics",
        "type": "open_ended",
        "difficulty": "medium",
        "topic": "Unit Economics & CAC Payback",
        "prompt": "CAC Payback Period lengthened from 9 months to 16 months over two quarters. What levers would you analyze for the CFO?",
        "expected_concepts": ["cac", "gross margin", "arpu", "channel mix", "conversion", "churn", "sales efficiency", "payback"],
        "sample_answer": "Decompose payback = CAC / (ARPU * Gross Margin). Check whether paid ad CPMs/sales cycle length inflated CAC, whether discounting or tier mix lowered ARPU, or whether COGS/support costs eroded gross margin, then reallocate spend toward high-LTV channels.",
    },
    {
        "id": "tech_fin_3",
        "domain": "finance_analytics",
        "type": "mcq",
        "difficulty": "easy",
        "topic": "Financial Statements",
        "prompt": "Why can a fast-growing company show positive Net Income yet experience negative Operating Cash Flow?",
        "options": [
            "Surging Accounts Receivable or inventory build-up ties up cash before customer collections arrive.",
            "Depreciation is a cash outflow added twice on the income statement.",
            "Issuing common stock reduces operating cash flow.",
            "Net Income excludes all revenue earned on credit.",
        ],
        "correct_index": 0,
        "explanation": "Accrual accounting recognizes credit sales in Net Income immediately, while working capital increases (AR, inventory) consume cash.",
        "expected_concepts": ["working capital", "accounts receivable", "accrual"],
        "sample_answer": "Working capital expansion such as rising Accounts Receivable delays cash collection relative to accrual profit.",
    },
    {
        "id": "tech_fin_4",
        "domain": "finance_analytics",
        "type": "open_ended",
        "difficulty": "hard",
        "topic": "Executive Dashboarding",
        "prompt": "How do you design an executive KPI dashboard so stakeholders trust the numbers and act quickly?",
        "expected_concepts": ["single source of truth", "definition", "granularity", "trend", "anomaly", "actionable", "sla", "benchmark"],
        "sample_answer": "Align on canonical metric definitions in a governed semantic layer, limit top-level view to 5-7 decision-driving KPIs with targets and WoW/YoY trends, show freshness SLAs and drill-downs by segment, and pair metrics with clear anomaly callouts.",
    },
]


SOFT_SKILLS_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "soft_swe_1",
        "domain": "software_engineering",
        "focus_area": "Conflict Resolution & Technical Tradeoffs",
        "prompt": "Tell me about a time you disagreed with a senior teammate on an architecture or implementation decision. How did you resolve it?",
        "expected_signals": ["data", "prototype", "listen", "tradeoff", "compromise", "team", "outcome", "measurable"],
        "star_guidance": "Describe the specific architectural disagreement (Situation/Task), how you gathered benchmarks or listened to constraints without ego (Action), and the measurable system outcome (Result).",
    },
    {
        "id": "soft_swe_2",
        "domain": "software_engineering",
        "focus_area": "Ownership Under Pressure",
        "prompt": "Describe a production outage or high-severity bug you owned. How did you communicate with stakeholders and prevent recurrence?",
        "expected_signals": ["mitigate", "root cause", "postmortem", "communicate", "timeline", "monitoring", "alert"],
        "star_guidance": "Highlight calm triage, transparent stakeholder updates, blameless postmortem, and concrete safeguards added afterward.",
    },
    {
        "id": "soft_swe_3",
        "domain": "software_engineering",
        "focus_area": "Mentorship & Collaboration",
        "prompt": "Share an example of helping unblock a struggling teammate or improving engineering velocity across your team.",
        "expected_signals": ["pair", "feedback", "documentation", "unblock", "review", "velocity", "impact"],
        "star_guidance": "Show empathy, constructive code review/pairing habits, and lasting team impact.",
    },
    {
        "id": "soft_ds_1",
        "domain": "data_science_ai",
        "focus_area": "Translating Ambiguity for Non-Technical Stakeholders",
        "prompt": "Describe a time you had to explain a complex model limitation, uncertainty, or negative experiment result to business leaders.",
        "expected_signals": ["simplify", "business impact", "tradeoff", "visualization", "aligned", "decision", "metric"],
        "star_guidance": "Focus on translating statistical concepts into business risk/value and driving a clear decision.",
    },
    {
        "id": "soft_ds_2",
        "domain": "data_science_ai",
        "focus_area": "Pragmatism vs Perfectionism",
        "prompt": "Tell me about a time you chose a simpler baseline model over a complex deep-learning approach under tight deadlines.",
        "expected_signals": ["baseline", "deadline", "latency", "interpretability", "iterate", "impact", "deployed"],
        "star_guidance": "Demonstrate product pragmatism, fast iteration, and measurable lift.",
    },
    {
        "id": "soft_ds_3",
        "domain": "data_science_ai",
        "focus_area": "Ethical AI & Bias Awareness",
        "prompt": "How have you handled biased, incomplete, or noisy data that threatened fairness or model reliability?",
        "expected_signals": ["audit", "subgroup", "bias", "fairness", "mitigate", "stakeholder", "monitor"],
        "star_guidance": "Show proactive data auditing, cross-functional escalation, and measurable fairness/accuracy improvements.",
    },
    {
        "id": "soft_cloud_1",
        "domain": "cloud_devops",
        "focus_area": "Incident Leadership & Composure",
        "prompt": "Walk me through a stressful multi-service outage where you acted as incident commander or key responder.",
        "expected_signals": ["triage", "delegate", "communicate", "rollback", "slo", "postmortem", "action items"],
        "star_guidance": "Emphasize structured delegation, status cadence, fast mitigation, and permanent reliability fixes.",
    },
    {
        "id": "soft_cloud_2",
        "domain": "cloud_devops",
        "focus_area": "Driving DevOps Culture Adoption",
        "prompt": "Tell me about a time developers resisted a new CI/CD, security gate, or observability standard. How did you win adoption?",
        "expected_signals": ["empathy", "friction", "automate", "template", "feedback", "adoption", "time saved"],
        "star_guidance": "Show how you reduced developer friction rather than policing from afar.",
    },
    {
        "id": "soft_cloud_3",
        "domain": "cloud_devops",
        "focus_area": "Cost vs Reliability Tradeoffs",
        "prompt": "Describe how you partnered with engineering or finance to cut cloud spend without hurting reliability.",
        "expected_signals": ["rightsizing", "visibility", "tradeoff", "savings", "slo", "collaborate"],
        "star_guidance": "Quantify cost savings alongside preserved latency/availability SLOs.",
    },
    {
        "id": "soft_sec_1",
        "domain": "cybersecurity",
        "focus_area": "Security vs Delivery Velocity",
        "prompt": "Tell me about a time you discovered a high-risk vulnerability right before a major launch. How did you negotiate with product and engineering?",
        "expected_signals": ["risk", "mitigation", "workaround", "launch", "collaborate", "fix", "timeline"],
        "star_guidance": "Demonstrate risk-based pragmatism—offering compensating controls or phased fixes rather than an arbitrary 'no'.",
    },
    {
        "id": "soft_sec_2",
        "domain": "cybersecurity",
        "focus_area": "Influencing Secure Habits",
        "prompt": "Describe how you turned a recurring security finding into an automated guardrail or developer-friendly workflow.",
        "expected_signals": ["automate", "enable", "training", "reduced", "recurring", "partnership"],
        "star_guidance": "Show security enablement mindset and measurable reduction in repeat vulnerabilities.",
    },
    {
        "id": "soft_sec_3",
        "domain": "cybersecurity",
        "focus_area": "Crisis Communication",
        "prompt": "How do you brief nervous executives during an active security investigation when all facts are not yet confirmed?",
        "expected_signals": ["facts", "unknowns", "next steps", "cadence", "calm", "evidence"],
        "star_guidance": "Separate verified facts from hypotheses, state containment actions, and set a clear update cadence.",
    },
    {
        "id": "soft_pm_1",
        "domain": "product_management",
        "focus_area": "Saying No & Stakeholder Alignment",
        "prompt": "Tell me about a time an executive or key client pushed hard for a custom feature that conflicted with your roadmap.",
        "expected_signals": ["evidence", "user research", "align", "alternative", "prioritize", "outcome"],
        "star_guidance": "Show active listening to the underlying business need, data-backed pushback, and win-win alignment.",
    },
    {
        "id": "soft_pm_2",
        "domain": "product_management",
        "focus_area": "Learning from Product Failure",
        "prompt": "Describe a feature launch that missed its target metrics. What did you learn and do next?",
        "expected_signals": ["hypothesis", "ownership", "retrospective", "iterate", "pivot", "user feedback"],
        "star_guidance": "Take full ownership without blaming engineering, dissect what broke in the hypothesis, and show what changed afterward.",
    },
    {
        "id": "soft_pm_3",
        "domain": "product_management",
        "focus_area": "Cross-Functional Execution",
        "prompt": "Share a story where engineering, design, and marketing had conflicting timelines. How did you ship on time?",
        "expected_signals": ["scope", "milestone", "communicate", "tradeoff", "unblock", "launched"],
        "star_guidance": "Highlight crisp scoping, early risk surfacing, and cohesive launch execution.",
    },
    {
        "id": "soft_fin_1",
        "domain": "finance_analytics",
        "focus_area": "Challenging Assumptions with Data",
        "prompt": "Tell me about a time your analysis contradicted leadership's intuition. How did you present it constructively?",
        "expected_signals": ["validate", "storytelling", "sensitivity", "stakeholder", "decision", "impact"],
        "star_guidance": "Show rigorous double-checking, non-defensive framing, and clear scenario recommendations.",
    },
    {
        "id": "soft_fin_2",
        "domain": "finance_analytics",
        "focus_area": "Ambiguous Data Requests",
        "prompt": "Describe a vague 'pull some numbers' request where you uncovered the true business decision and delivered actionable insights.",
        "expected_signals": ["clarify", "objective", "framework", "insight", "action", "time saved"],
        "star_guidance": "Demonstrate consultative questioning before querying, leading to a concrete business decision.",
    },
    {
        "id": "soft_fin_3",
        "domain": "finance_analytics",
        "focus_area": "Cross-Team Data Governance",
        "prompt": "Share how you resolved conflicting metric definitions between Sales, Finance, and Product.",
        "expected_signals": ["reconcile", "definition", "workshop", "documentation", "trust", "single source"],
        "star_guidance": "Emphasize facilitation, transparent reconciliation, and durable governance.",
    },
]


# ==============================================================================
# 2. SQLite Persistence Layer
# ==============================================================================

DEFAULT_DB_PATH = os.environ.get("DB_PATH") or (
    "/tmp/prepvision.db"
    if os.environ.get("VERCEL")
    else os.path.join(
        str(BASE_DIR),
        "prepvision.db",
    )
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_connection(db_path: str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row_factory enabled and clean commit/close."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r["name"] == column for r in rows)


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initialize all database tables and migrate legacy schemas if needed."""
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                preferred_domain TEXT NOT NULL DEFAULT 'software_engineering',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS daily_quiz_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL DEFAULT 0,
                domain TEXT NOT NULL,
                quiz_date TEXT NOT NULL,
                score REAL NOT NULL,
                correct_count INTEGER NOT NULL,
                total_count INTEGER NOT NULL,
                xp_earned INTEGER NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(user_id, domain, quiz_date)
            );

            CREATE TABLE IF NOT EXISTS module_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL DEFAULT 0,
                module TEXT NOT NULL,
                domain TEXT NOT NULL,
                score REAL NOT NULL,
                max_score REAL NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS interview_sessions (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL DEFAULT 0,
                domain TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                candidate_name TEXT NOT NULL,
                questions_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS interview_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                answer_text TEXT NOT NULL,
                duration_seconds REAL NOT NULL DEFAULT 0,
                overall_score REAL NOT NULL,
                rubric_json TEXT NOT NULL,
                camera_metrics_json TEXT NOT NULL,
                feedback TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES interview_sessions(id)
            );
            """
        )

        # Lightweight migration for pre-auth tables if they already existed
        if not _column_exists(conn, "module_attempts", "user_id"):
            conn.execute("ALTER TABLE module_attempts ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
        if not _column_exists(conn, "interview_sessions", "user_id"):
            conn.execute("ALTER TABLE interview_sessions ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
        if not _column_exists(conn, "daily_quiz_attempts", "user_id"):
            conn.executescript(
                """
                CREATE TABLE daily_quiz_attempts_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL DEFAULT 0,
                    domain TEXT NOT NULL,
                    quiz_date TEXT NOT NULL,
                    score REAL NOT NULL,
                    correct_count INTEGER NOT NULL,
                    total_count INTEGER NOT NULL,
                    xp_earned INTEGER NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(user_id, domain, quiz_date)
                );
                INSERT INTO daily_quiz_attempts_new (
                    id, user_id, domain, quiz_date, score, correct_count, total_count, xp_earned, details_json, created_at
                )
                SELECT id, 0, domain, quiz_date, score, correct_count, total_count, xp_earned, details_json, created_at
                FROM daily_quiz_attempts;
                DROP TABLE daily_quiz_attempts;
                ALTER TABLE daily_quiz_attempts_new RENAME TO daily_quiz_attempts;
                """
            )


def record_module_attempt(
    db_path: str,
    module: str,
    domain: str,
    score: float,
    max_score: float,
    metadata: dict[str, Any],
    user_id: int = 0,
) -> int:
    """Persist an attempt from aptitude, technical, or soft-skills modules."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO module_attempts (user_id, module, domain, score, max_score, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, module, domain, score, max_score, json.dumps(metadata), utc_now_iso()),
        )
        return int(cur.lastrowid)


def fetch_module_attempts(
    db_path: str,
    domain: str | None = None,
    module: str | None = None,
    user_id: int | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Fetch recent module attempts with optional domain, module, and user filters."""
    clauses: list[str] = []
    params: list[Any] = []
    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(user_id)
    if domain:
        clauses.append("domain = ?")
        params.append(domain)
    if module:
        clauses.append("module = ?")
        params.append(module)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, user_id, module, domain, score, max_score, metadata_json, created_at
            FROM module_attempts
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

    return [
        {
            "id": row["id"],
            "user_id": row["user_id"],
            "module": row["module"],
            "domain": row["domain"],
            "score": row["score"],
            "max_score": row["max_score"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


# ==============================================================================
# 3. Domains & Readiness Analytics
# ==============================================================================

def validate_domain(domain: str) -> dict[str, Any]:
    """Return domain metadata or raise ValueError if unknown."""
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain '{domain}'. Valid domains: {', '.join(DOMAINS.keys())}")
    return DOMAINS[domain]


def list_domains() -> list[dict[str, Any]]:
    """List all supported interview domains with content counts."""
    result: list[dict[str, Any]] = []
    for domain_id, info in DOMAINS.items():
        result.append(
            {
                **info,
                "counts": {
                    "aptitude": sum(1 for q in APTITUDE_QUESTIONS if q["domain"] == domain_id),
                    "technical": sum(1 for q in TECHNICAL_CHALLENGES if q["domain"] == domain_id),
                    "soft_skills": sum(1 for q in SOFT_SKILLS_SCENARIOS if q["domain"] == domain_id),
                },
            }
        )
    return result


def compute_streak(dates: list[str]) -> int:
    """Compute consecutive-day streak ending at the most recent activity date."""
    if not dates:
        return 0
    from datetime import date, timedelta

    unique_dates = sorted({date.fromisoformat(d) for d in dates}, reverse=True)
    streak = 1
    for idx in range(len(unique_dates) - 1):
        if unique_dates[idx] - unique_dates[idx + 1] == timedelta(days=1):
            streak += 1
        else:
            break
    return streak


def get_dashboard_summary(
    db_path: str,
    domain: str | None = None,
    user_id: int | None = None,
) -> dict[str, Any]:
    """Aggregate readiness score, module averages, daily streak, and recent activity."""
    if domain:
        validate_domain(domain)

    attempts = fetch_module_attempts(db_path, domain=domain, user_id=user_id, limit=100)

    module_names = ["aptitude", "technical", "soft_skills", "webcam_interview"]
    module_stats: dict[str, dict[str, Any]] = {}
    for mod in module_names:
        mod_attempts = [a for a in attempts if a["module"] == mod]
        if mod_attempts:
            pcts = [round((a["score"] / a["max_score"]) * 100, 1) if a["max_score"] else 0.0 for a in mod_attempts]
            avg_score = round(sum(pcts) / len(pcts), 1)
            best_score = round(max(pcts), 1)
        else:
            avg_score = 0.0
            best_score = 0.0
        module_stats[mod] = {
            "attempts": len(mod_attempts),
            "avg_score": avg_score,
            "best_score": best_score,
        }

    with get_connection(db_path) as conn:
        q_clauses: list[str] = []
        q_params: list[Any] = []
        if user_id is not None:
            q_clauses.append("user_id = ?")
            q_params.append(user_id)
        if domain:
            q_clauses.append("domain = ?")
            q_params.append(domain)
        q_where = f"WHERE {' AND '.join(q_clauses)}" if q_clauses else ""

        quiz_rows = conn.execute(
            f"SELECT domain, quiz_date, score, xp_earned, created_at FROM daily_quiz_attempts {q_where} ORDER BY quiz_date DESC",
            q_params,
        ).fetchall()

        interview_count = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM interview_sessions {q_where}",
            q_params,
        ).fetchone()["cnt"]

    quiz_dates = [row["quiz_date"] for row in quiz_rows]
    streak = compute_streak(quiz_dates)
    total_xp = sum(int(row["xp_earned"]) for row in quiz_rows) + sum(int(a["score"]) for a in attempts)
    quiz_avg = round(sum(float(r["score"]) for r in quiz_rows) / len(quiz_rows), 1) if quiz_rows else 0.0

    # Weighted readiness across active modules + daily quiz
    weighted_inputs = [
        module_stats["aptitude"]["avg_score"],
        module_stats["technical"]["avg_score"],
        module_stats["soft_skills"]["avg_score"],
        module_stats["webcam_interview"]["avg_score"],
        quiz_avg,
    ]
    active_scores = [s for s in weighted_inputs if s > 0]
    readiness_score = round(sum(active_scores) / len(active_scores), 1) if active_scores else 0.0

    return {
        "domain": domain or "all",
        "readiness_score": readiness_score,
        "daily_streak": streak,
        "daily_quizzes_completed": len(quiz_rows),
        "daily_quiz_avg": quiz_avg,
        "interview_sessions_count": int(interview_count),
        "total_xp": total_xp,
        "modules": module_stats,
        "recent_attempts": attempts[:8],
    }


# ==============================================================================
# 4. Authentication & User Profiles
# ==============================================================================

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def register_user(
    db_path: str,
    full_name: str,
    email: str,
    password: str,
    preferred_domain: str = "software_engineering",
) -> dict[str, Any]:
    """Create a new user account with salted password hashing."""
    clean_name = (full_name or "").strip()
    clean_email = (email or "").strip().lower()
    if len(clean_name) < 2:
        raise ValueError("Full name must be at least 2 characters.")
    if not EMAIL_RE.match(clean_email):
        raise ValueError("Please enter a valid email address.")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    validate_domain(preferred_domain)

    pw_hash = generate_password_hash(password)
    created_at = utc_now_iso()

    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
        if existing:
            raise ValueError("An account with this email already exists.")
        cur = conn.execute(
            """
            INSERT INTO users (full_name, email, password_hash, preferred_domain, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_name, clean_email, pw_hash, preferred_domain, created_at),
        )
        user_id = int(cur.lastrowid)

    return {
        "id": user_id,
        "full_name": clean_name,
        "email": clean_email,
        "preferred_domain": preferred_domain,
        "created_at": created_at,
    }


def authenticate_user(db_path: str, email: str, password: str) -> dict[str, Any]:
    """Verify email and password, returning user profile or raising PermissionError."""
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        raise ValueError("Email and password are required.")

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, full_name, email, password_hash, preferred_domain, created_at FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()

    if not row or not check_password_hash(row["password_hash"], password):
        raise PermissionError("Invalid email or password.")

    return {
        "id": row["id"],
        "full_name": row["full_name"],
        "email": row["email"],
        "preferred_domain": row["preferred_domain"],
        "created_at": row["created_at"],
    }


def get_user_by_id(db_path: str, user_id: int) -> dict[str, Any] | None:
    """Fetch public user profile by primary key."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, full_name, email, preferred_domain, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row["id"],
        "full_name": row["full_name"],
        "email": row["email"],
        "preferred_domain": row["preferred_domain"],
        "created_at": row["created_at"],
    }


# ==============================================================================
# 5. Daily Quiz & Streak Engine
# ==============================================================================

def _daily_pool_for_domain(domain: str, quiz_date: str) -> list[dict[str, Any]]:
    """Build a deterministic daily set of 5 MCQ questions for the given domain & date."""
    validate_domain(domain)
    apt_items = [
        {**q, "source_module": "aptitude"}
        for q in APTITUDE_QUESTIONS
        if q["domain"] == domain
    ]
    tech_mcqs = [
        {**q, "source_module": "technical"}
        for q in TECHNICAL_CHALLENGES
        if q["domain"] == domain and q["type"] == "mcq"
    ]
    # Also include cross-domain aptitude/tech MCQs if needed to ensure 5 items
    combined = apt_items + tech_mcqs
    if len(combined) < 5:
        extras = [
            {**q, "source_module": "aptitude"}
            for q in APTITUDE_QUESTIONS
            if q["domain"] != domain
        ]
        combined.extend(extras)

    seed = int(hashlib.sha256(f"{domain}:{quiz_date}".encode("utf-8")).hexdigest(), 16)
    rng = random.Random(seed)
    chosen = combined[:5] if len(combined) <= 5 else rng.sample(combined, 5)
    return chosen


def get_daily_quiz(
    db_path: str,
    domain: str,
    quiz_date: str | None = None,
    user_id: int = 0,
) -> dict[str, Any]:
    """Return today's daily quiz (without answer keys) and completion state."""
    target_date = quiz_date or date.today().isoformat()
    pool = _daily_pool_for_domain(domain, target_date)

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT score, correct_count, total_count, xp_earned, details_json, created_at FROM daily_quiz_attempts WHERE user_id = ? AND domain = ? AND quiz_date = ?",
            (user_id, domain, target_date),
        ).fetchone()
        all_dates = [
            r["quiz_date"]
            for r in conn.execute(
                "SELECT quiz_date FROM daily_quiz_attempts WHERE user_id = ? AND domain = ?",
                (user_id, domain),
            ).fetchall()
        ]

    sanitized_questions = [
        {
            "id": q["id"],
            "source_module": q["source_module"],
            "category": q.get("category") or q.get("topic", "general"),
            "difficulty": q.get("difficulty", "medium"),
            "prompt": q["prompt"],
            "options": q["options"],
        }
        for q in pool
    ]

    previous_result = None
    if existing:
        previous_result = {
            "score": existing["score"],
            "correct_count": existing["correct_count"],
            "total_count": existing["total_count"],
            "xp_earned": existing["xp_earned"],
            "details": json.loads(existing["details_json"]),
            "submitted_at": existing["created_at"],
        }

    return {
        "domain": domain,
        "quiz_date": target_date,
        "completed": existing is not None,
        "streak": compute_streak(all_dates),
        "questions": sanitized_questions,
        "previous_result": previous_result,
    }


def submit_daily_quiz(
    db_path: str,
    domain: str,
    answers: dict[str, int],
    quiz_date: str | None = None,
    user_id: int = 0,
) -> dict[str, Any]:
    """Grade today's daily quiz, award XP, and update streak history."""
    target_date = quiz_date or date.today().isoformat()
    pool = _daily_pool_for_domain(domain, target_date)

    if not isinstance(answers, dict) or not answers:
        raise ValueError("Answers map is required and cannot be empty.")

    correct_count = 0
    details: list[dict[str, Any]] = []
    for q in pool:
        qid = q["id"]
        selected = answers.get(qid)
        is_correct = selected == q["correct_index"]
        if is_correct:
            correct_count += 1
        details.append(
            {
                "id": qid,
                "prompt": q["prompt"],
                "selected_index": selected,
                "correct_index": q["correct_index"],
                "is_correct": is_correct,
                "explanation": q["explanation"],
            }
        )

    total = len(pool)
    score = round((correct_count / total) * 100, 1) if total else 0.0
    xp_earned = correct_count * 25 + (30 if correct_count == total else 10)

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM daily_quiz_attempts WHERE user_id = ? AND domain = ? AND quiz_date = ?",
            (user_id, domain, target_date),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE daily_quiz_attempts
                SET score = ?, correct_count = ?, total_count = ?, xp_earned = ?, details_json = ?, created_at = ?
                WHERE id = ?
                """,
                (score, correct_count, total, xp_earned, json.dumps(details), utc_now_iso(), existing["id"]),
            )
        else:
            conn.execute(
                """
                INSERT INTO daily_quiz_attempts (user_id, domain, quiz_date, score, correct_count, total_count, xp_earned, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, domain, target_date, score, correct_count, total, xp_earned, json.dumps(details), utc_now_iso()),
            )

        all_dates = [
            r["quiz_date"]
            for r in conn.execute(
                "SELECT quiz_date FROM daily_quiz_attempts WHERE user_id = ? AND domain = ?",
                (user_id, domain),
            ).fetchall()
        ]

    return {
        "domain": domain,
        "quiz_date": target_date,
        "score": score,
        "correct_count": correct_count,
        "total_count": total,
        "xp_earned": xp_earned,
        "streak": compute_streak(all_dates),
        "details": details,
    }


# ==============================================================================
# 6. Aptitude & Reasoning Trainer
# ==============================================================================

VALID_CATEGORIES = {"quantitative", "logical", "verbal", "data_interpretation"}


def get_aptitude_questions(domain: str, category: str | None = None) -> list[dict[str, Any]]:
    """Return aptitude questions for a domain (optionally filtered by category), hiding answer keys."""
    validate_domain(domain)
    if category and category != "all" and category not in VALID_CATEGORIES:
        raise ValueError(f"Unsupported aptitude category '{category}'.")

    items = [
        q
        for q in APTITUDE_QUESTIONS
        if q["domain"] == domain and (not category or category == "all" or q["category"] == category)
    ]
    return [
        {
            "id": q["id"],
            "domain": q["domain"],
            "category": q["category"],
            "difficulty": q["difficulty"],
            "prompt": q["prompt"],
            "options": q["options"],
        }
        for q in items
    ]


def evaluate_aptitude(
    db_path: str,
    domain: str,
    answers: dict[str, int],
    time_spent_seconds: float = 0.0,
    user_id: int = 0,
) -> dict[str, Any]:
    """Grade submitted aptitude responses, compute category breakdown, and save attempt."""
    validate_domain(domain)
    if not isinstance(answers, dict) or not answers:
        raise ValueError("Answers map is required and cannot be empty.")

    question_map = {q["id"]: q for q in APTITUDE_QUESTIONS if q["domain"] == domain}
    # Allow cross-domain lookup if a user submits any known aptitude ID
    all_map = {q["id"]: q for q in APTITUDE_QUESTIONS}

    results: list[dict[str, Any]] = []
    category_totals: dict[str, dict[str, int]] = {}
    correct_count = 0

    for qid, selected_idx in answers.items():
        q = question_map.get(qid) or all_map.get(qid)
        if not q:
            raise ValueError(f"Unknown aptitude question id '{qid}'.")
        is_correct = selected_idx == q["correct_index"]
        if is_correct:
            correct_count += 1

        cat = q["category"]
        if cat not in category_totals:
            category_totals[cat] = {"correct": 0, "total": 0}
        category_totals[cat]["total"] += 1
        if is_correct:
            category_totals[cat]["correct"] += 1

        results.append(
            {
                "id": qid,
                "category": cat,
                "prompt": q["prompt"],
                "selected_index": selected_idx,
                "correct_index": q["correct_index"],
                "is_correct": is_correct,
                "explanation": q["explanation"],
            }
        )

    total = len(results)
    score_pct = round((correct_count / total) * 100, 1) if total else 0.0
    category_breakdown = {
        cat: round((counts["correct"] / counts["total"]) * 100, 1)
        for cat, counts in category_totals.items()
    }

    avg_seconds_per_q = round(time_spent_seconds / total, 1) if total and time_spent_seconds > 0 else 0.0
    pacing_rating = (
        "Fast & Accurate"
        if score_pct >= 75 and 0 < avg_seconds_per_q <= 45
        else "Steady"
        if score_pct >= 50
        else "Needs Timed Practice"
    )

    record_module_attempt(
        db_path=db_path,
        module="aptitude",
        domain=domain,
        score=score_pct,
        max_score=100.0,
        metadata={
            "correct": correct_count,
            "total": total,
            "category_breakdown": category_breakdown,
            "time_spent_seconds": time_spent_seconds,
        },
        user_id=user_id,
    )

    return {
        "domain": domain,
        "score": score_pct,
        "correct_count": correct_count,
        "total_count": total,
        "avg_seconds_per_question": avg_seconds_per_q,
        "pacing_rating": pacing_rating,
        "category_breakdown": category_breakdown,
        "results": results,
    }


# ==============================================================================
# 7. Technical Knowledge Lab
# ==============================================================================

def get_technical_challenges(domain: str) -> list[dict[str, Any]]:
    """Return technical challenges (MCQs + open-ended) for a domain without answer keys."""
    validate_domain(domain)
    challenges = [c for c in TECHNICAL_CHALLENGES if c["domain"] == domain]
    sanitized: list[dict[str, Any]] = []
    for c in challenges:
        item = {
            "id": c["id"],
            "domain": c["domain"],
            "type": c["type"],
            "difficulty": c["difficulty"],
            "topic": c["topic"],
            "prompt": c["prompt"],
        }
        if c["type"] == "mcq":
            item["options"] = c["options"]
        sanitized.append(item)
    return sanitized


def _tokenize_lower(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def evaluate_technical_answer(
    db_path: str,
    challenge_id: str,
    answer_text: str = "",
    selected_index: int | None = None,
    user_id: int = 0,
) -> dict[str, Any]:
    """Evaluate either an MCQ selection or an open-ended technical response."""
    challenge = next((c for c in TECHNICAL_CHALLENGES if c["id"] == challenge_id), None)
    if not challenge:
        raise ValueError(f"Unknown technical challenge id '{challenge_id}'.")

    domain = challenge["domain"]

    if challenge["type"] == "mcq":
        if selected_index is None:
            raise ValueError("selected_index is required for MCQ technical challenges.")
        is_correct = selected_index == challenge["correct_index"]
        score = 100.0 if is_correct else 0.0
        feedback = (
            "Correct! " + challenge["explanation"]
            if is_correct
            else f"Incorrect. {challenge['explanation']}"
        )
        result = {
            "challenge_id": challenge_id,
            "domain": domain,
            "type": "mcq",
            "topic": challenge["topic"],
            "score": score,
            "is_correct": is_correct,
            "correct_index": challenge["correct_index"],
            "matched_concepts": challenge["expected_concepts"] if is_correct else [],
            "missing_concepts": [] if is_correct else challenge["expected_concepts"],
            "feedback": feedback,
            "sample_answer": challenge["sample_answer"],
        }
    else:
        cleaned = _tokenize_lower(answer_text)
        if not cleaned:
            raise ValueError("answer_text is required for open-ended technical challenges.")

        expected = challenge["expected_concepts"]
        matched = [concept for concept in expected if concept.lower() in cleaned]
        missing = [concept for concept in expected if concept.lower() not in cleaned]

        concept_coverage = (len(matched) / len(expected)) if expected else 0.0
        word_count = len(cleaned.split())

        # Depth & clarity heuristics: structured reasoning markers and adequate technical detail
        structure_markers = [
            "because",
            "therefore",
            "tradeoff",
            "first",
            "second",
            "however",
            "for example",
            "latency",
            "scale",
            "measure",
        ]
        marker_hits = sum(1 for m in structure_markers if m in cleaned)
        depth_score = min(1.0, word_count / 45.0) * 0.7 + min(1.0, marker_hits / 3.0) * 0.3

        score = round((concept_coverage * 0.7 + depth_score * 0.3) * 100, 1)
        score = min(100.0, max(5.0, score))

        if score >= 80:
            verdict = "Strong senior-level coverage of core concepts and engineering tradeoffs."
        elif score >= 55:
            verdict = "Solid foundation; weave in the missing technical mechanisms and concrete tradeoffs."
        else:
            verdict = "Brief or high-level response. Expand with concrete architecture, mechanisms, and failure handling."

        result = {
            "challenge_id": challenge_id,
            "domain": domain,
            "type": "open_ended",
            "topic": challenge["topic"],
            "score": score,
            "word_count": word_count,
            "concept_coverage_pct": round(concept_coverage * 100, 1),
            "matched_concepts": matched,
            "missing_concepts": missing,
            "feedback": verdict,
            "sample_answer": challenge["sample_answer"],
        }

    record_module_attempt(
        db_path=db_path,
        module="technical",
        domain=domain,
        score=result["score"],
        max_score=100.0,
        metadata={
            "challenge_id": challenge_id,
            "topic": challenge["topic"],
            "type": challenge["type"],
        },
        user_id=user_id,
    )
    return result


# ==============================================================================
# 8. Soft Skills & STAR Coach
# ==============================================================================

FILLER_PATTERNS = [
    r"\bum+\b",
    r"\buh+\b",
    r"\blike\b",
    r"\byou know\b",
    r"\bbasically\b",
    r"\bactually\b",
    r"\bsort of\b",
    r"\bkind of\b",
]

STAR_MARKERS = {
    "situation": ["when i was", "at my previous", "last year", "during a", "in our team", "project", "context", "situation"],
    "task": ["my role", "responsible for", "goal was", "needed to", "tasked with", "challenge was", "objective"],
    "action": ["i decided", "i built", "i led", "i proposed", "i collaborated", "i implemented", "i spoke", "i organized", "we designed"],
    "result": ["result", "outcome", "reduced", "increased", "improved", "saved", "launched", "resolved", "%", "metrics", "learned"],
}


def get_soft_skills_scenarios(domain: str) -> list[dict[str, Any]]:
    """Return behavioral & soft-skills prompts for a domain."""
    validate_domain(domain)
    return [
        {
            "id": s["id"],
            "domain": s["domain"],
            "focus_area": s["focus_area"],
            "prompt": s["prompt"],
            "star_guidance": s["star_guidance"],
        }
        for s in SOFT_SKILLS_SCENARIOS
        if s["domain"] == domain
    ]


def analyze_communication(text: str, duration_seconds: float = 0.0) -> dict[str, Any]:
    """Analyze STAR structure, filler-word density, ownership voice, and speaking pace."""
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    words = cleaned.split()
    word_count = len(words)

    # Filler word count
    filler_hits: dict[str, int] = {}
    total_fillers = 0
    for pattern in FILLER_PATTERNS:
        matches = re.findall(pattern, cleaned)
        if matches:
            label = pattern.replace(r"\b", "").replace("+", "")
            filler_hits[label] = len(matches)
            total_fillers += len(matches)

    filler_rate = round((total_fillers / max(1, word_count)) * 100, 1)

    # STAR detection
    star_detected: dict[str, bool] = {}
    for component, markers in STAR_MARKERS.items():
        star_detected[component] = any(marker in cleaned for marker in markers)

    star_score = round((sum(1 for v in star_detected.values() if v) / 4.0) * 100, 1)

    # Ownership ("I" vs vague passive) and quantitative impact check
    ownership_hits = len(re.findall(r"\bi\b", cleaned))
    has_quant_impact = bool(re.search(r"\d+%|\d+x|\$\d+|\d+\s*(ms|minutes|hours|days|users)", cleaned))

    wpm = round((word_count / duration_seconds) * 60, 1) if duration_seconds > 5 else 0.0
    pace_feedback = (
        "Ideal speaking pace (120–160 WPM)"
        if 115 <= wpm <= 165
        else "Slightly fast — pause between STAR sections"
        if wpm > 165
        else "Measured pace — add brisk momentum on key outcomes"
        if wpm > 0
        else "Typed/untimed submission"
    )

    clarity_score = max(
        10.0,
        min(100.0, 85.0 - filler_rate * 4.0 + (10.0 if has_quant_impact else 0.0) + min(5.0, ownership_hits * 1.5)),
    )

    return {
        "word_count": word_count,
        "filler_count": total_fillers,
        "filler_rate_pct": filler_rate,
        "filler_breakdown": filler_hits,
        "star_components": star_detected,
        "star_score": star_score,
        "has_quantified_result": has_quant_impact,
        "wpm": wpm,
        "pace_feedback": pace_feedback,
        "clarity_score": round(clarity_score, 1),
    }


def evaluate_soft_skills_response(
    db_path: str,
    scenario_id: str,
    answer_text: str,
    duration_seconds: float = 0.0,
    user_id: int = 0,
) -> dict[str, Any]:
    """Evaluate a behavioral/soft-skill answer on STAR structure, domain signals, and clarity."""
    scenario = next((s for s in SOFT_SKILLS_SCENARIOS if s["id"] == scenario_id), None)
    if not scenario:
        raise ValueError(f"Unknown soft-skills scenario id '{scenario_id}'.")

    cleaned = re.sub(r"\s+", " ", answer_text.lower()).strip()
    if not cleaned:
        raise ValueError("answer_text cannot be empty.")

    comm = analyze_communication(answer_text, duration_seconds=duration_seconds)
    expected_signals = scenario["expected_signals"]
    matched_signals = [sig for sig in expected_signals if sig in cleaned]
    signal_score = round((len(matched_signals) / len(expected_signals)) * 100, 1) if expected_signals else 0.0

    length_bonus = min(100.0, (comm["word_count"] / 70.0) * 100.0)
    overall_score = round(
        comm["star_score"] * 0.40
        + comm["clarity_score"] * 0.30
        + signal_score * 0.20
        + length_bonus * 0.10,
        1,
    )
    overall_score = min(100.0, max(10.0, overall_score))

    missing_star = [k.upper() for k, present in comm["star_components"].items() if not present]
    tips: list[str] = []
    if missing_star:
        tips.append(f"Strengthen missing STAR elements: {', '.join(missing_star)}.")
    if not comm["has_quantified_result"]:
        tips.append("Add a concrete metric or measurable outcome (e.g., % faster, hours saved, zero regressions).")
    if comm["filler_count"] > 2:
        tips.append(f"Trim filler words ({comm['filler_count']} detected) by pausing briefly before transitions.")
    if not tips:
        tips.append("Well-structured behavioral response with clear personal ownership and measurable results.")

    record_module_attempt(
        db_path=db_path,
        module="soft_skills",
        domain=scenario["domain"],
        score=overall_score,
        max_score=100.0,
        metadata={
            "scenario_id": scenario_id,
            "focus_area": scenario["focus_area"],
            "star_score": comm["star_score"],
            "filler_count": comm["filler_count"],
        },
        user_id=user_id,
    )

    return {
        "scenario_id": scenario_id,
        "domain": scenario["domain"],
        "focus_area": scenario["focus_area"],
        "score": overall_score,
        "signal_score": signal_score,
        "matched_signals": matched_signals,
        "communication": comm,
        "coaching_tips": tips,
    }


# ==============================================================================
# 9. Webcam Mock Interview & OpenCV Analyzer
# ==============================================================================

VALID_DIFFICULTIES = {"entry", "mid", "senior"}


def analyze_webcam_frame(image_base64: str) -> dict[str, Any]:
    """
    Analyze a captured webcam frame using OpenCV & NumPy.

    Evaluates lighting brightness, contrast, Laplacian sharpness, and center-region
    subject framing without requiring external model downloads.
    """
    if not image_base64 or not isinstance(image_base64, str):
        raise ValueError("image_base64 is required.")

    payload = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("Could not decode image bytes.")

    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    sharpness_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Lighting rating (ideal indoor webcam luminance ~75-185)
    if mean_brightness < 45:
        lighting_status = "Too Dark"
        lighting_score = max(15.0, (mean_brightness / 45.0) * 60.0)
    elif mean_brightness > 215:
        lighting_status = "Overexposed"
        lighting_score = max(40.0, 100.0 - (mean_brightness - 215) * 1.5)
    else:
        lighting_status = "Well Lit"
        distance_from_ideal = abs(mean_brightness - 125.0)
        lighting_score = max(70.0, 100.0 - distance_from_ideal * 0.35)

    # Focus / sharpness score
    sharpness_score = min(100.0, max(20.0, (sharpness_var / 120.0) * 100.0))

    # Center-ROI vs periphery edge & skin/presence balance for framing & eye-line proxy
    y1, y2 = int(height * 0.15), int(height * 0.85)
    x1, x2 = int(width * 0.25), int(width * 0.75)
    center_roi = gray[y1:y2, x1:x2]
    edges = cv2.Canny(gray, 50, 150)
    center_edges = float(np.mean(edges[y1:y2, x1:x2])) if center_roi.size else 0.0
    total_edges = float(np.mean(edges)) + 1e-5
    center_focus_ratio = center_edges / total_edges

    # Skin-tone warmth presence in YCrCb inside center upper zone
    ycrcb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    skin_ratio = float(np.mean(skin_mask > 0)) if skin_mask.size else 0.0

    # Presence confidence combines visual contrast, central edge energy, and warmth presence
    subject_detected = (contrast_std > 12.0) and (center_focus_ratio >= 0.75 or skin_ratio >= 0.04)
    if not subject_detected:
        framing_status = "Low Subject Presence / Blank Frame"
        framing_score = 35.0
    elif center_focus_ratio >= 1.05 or skin_ratio >= 0.08:
        framing_status = "Centered & Camera-Ready"
        framing_score = 92.0
    else:
        framing_status = "Present — Adjust Center Framing"
        framing_score = 74.0

    presence_score = round(lighting_score * 0.35 + framing_score * 0.45 + sharpness_score * 0.20, 1)

    tips: list[str] = []
    if lighting_status == "Too Dark":
        tips.append("Increase front-facing light so your face is clearly visible.")
    elif lighting_status == "Overexposed":
        tips.append("Reduce direct backlight or screen glare behind you.")
    if not subject_detected:
        tips.append("Ensure your camera is uncovered and sit centered within the frame.")
    elif framing_score < 85:
        tips.append("Center your shoulders and keep eyes near the upper third of the frame.")
    if sharpness_score < 45:
        tips.append("Clean your camera lens or stabilize your webcam for sharper focus.")
    if not tips:
        tips.append("Great framing, balanced lighting, and steady camera presence.")

    return {
        "resolution": f"{width}x{height}",
        "brightness": round(mean_brightness, 1),
        "contrast": round(contrast_std, 1),
        "sharpness": round(sharpness_var, 1),
        "lighting_status": lighting_status,
        "framing_status": framing_status,
        "subject_detected": bool(subject_detected),
        "presence_score": presence_score,
        "tips": tips,
    }


def start_interview_session(
    db_path: str,
    domain: str,
    difficulty: str = "mid",
    candidate_name: str = "Candidate",
    user_id: int = 0,
) -> dict[str, Any]:
    """Create a multi-round webcam mock interview session tailored to the domain."""
    domain_info = validate_domain(domain)
    if difficulty not in VALID_DIFFICULTIES:
        raise ValueError(f"Unsupported difficulty '{difficulty}'. Choose from: entry, mid, senior.")

    tech_open = [c for c in TECHNICAL_CHALLENGES if c["domain"] == domain and c["type"] == "open_ended"]
    tech_all = [c for c in TECHNICAL_CHALLENGES if c["domain"] == domain]
    soft_items = [s for s in SOFT_SKILLS_SCENARIOS if s["domain"] == domain]
    apt_items = [a for a in APTITUDE_QUESTIONS if a["domain"] == domain]

    selected_questions: list[dict[str, Any]] = []

    if tech_open:
        q = tech_open[0]
        selected_questions.append(
            {
                "question_id": q["id"],
                "round": "Technical Deep-Dive",
                "topic": q["topic"],
                "prompt": q["prompt"],
                "expected_keywords": q["expected_concepts"],
                "recommended_seconds": 120,
            }
        )
    if len(tech_open) > 1:
        q2 = tech_open[1]
        selected_questions.append(
            {
                "question_id": q2["id"],
                "round": "Architecture & Problem Solving",
                "topic": q2["topic"],
                "prompt": q2["prompt"],
                "expected_keywords": q2["expected_concepts"],
                "recommended_seconds": 120,
            }
        )
    elif len(tech_all) > 1:
        q2 = tech_all[1]
        selected_questions.append(
            {
                "question_id": q2["id"],
                "round": "Technical Foundations",
                "topic": q2["topic"],
                "prompt": q2["prompt"],
                "expected_keywords": q2.get("expected_concepts", []),
                "recommended_seconds": 90,
            }
        )

    if soft_items:
        s = soft_items[0]
        selected_questions.append(
            {
                "question_id": s["id"],
                "round": "Behavioral & Soft Skills (STAR)",
                "topic": s["focus_area"],
                "prompt": s["prompt"],
                "expected_keywords": s["expected_signals"],
                "recommended_seconds": 120,
            }
        )

    if apt_items:
        a = apt_items[0]
        selected_questions.append(
            {
                "question_id": a["id"],
                "round": "Analytical Reasoning Check",
                "topic": a["category"].replace("_", " ").title(),
                "prompt": f"Walk through your reasoning verbally: {a['prompt']} Options: {', '.join(a['options'])}",
                "expected_keywords": [a["options"][a["correct_index"]].lower().split()[0], "because", "therefore"],
                "recommended_seconds": 90,
            }
        )

    session_id = str(uuid.uuid4())[:12]
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO interview_sessions (id, user_id, domain, difficulty, candidate_name, questions_json, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 'active', ?)
            """,
            (
                session_id,
                user_id,
                domain,
                difficulty,
                candidate_name.strip() or "Candidate",
                json.dumps(selected_questions),
                utc_now_iso(),
            ),
        )

    return {
        "session_id": session_id,
        "domain": domain,
        "domain_name": domain_info["name"],
        "difficulty": difficulty,
        "candidate_name": candidate_name.strip() or "Candidate",
        "questions": [
            {k: v for k, v in q.items() if k != "expected_keywords"}
            for q in selected_questions
        ],
    }


def submit_interview_answer(
    db_path: str,
    session_id: str,
    question_id: str,
    answer_text: str,
    duration_seconds: float = 0.0,
    camera_metrics: dict[str, Any] | None = None,
    user_id: int = 0,
) -> dict[str, Any]:
    """Score an interview response across content, STAR/structure, and webcam delivery."""
    if not answer_text or not answer_text.strip():
        raise ValueError("answer_text is required.")

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, domain, difficulty, candidate_name, questions_json FROM interview_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
    if not row:
        raise LookupError(f"Interview session '{session_id}' not found.")

    questions = json.loads(row["questions_json"])
    question = next((q for q in questions if q["question_id"] == question_id), None)
    if not question:
        raise ValueError(f"Question '{question_id}' does not belong to session '{session_id}'.")

    cleaned = answer_text.lower()
    expected = question.get("expected_keywords", [])
    matched = [kw for kw in expected if kw.lower() in cleaned]
    content_coverage = (len(matched) / len(expected)) * 100.0 if expected else 75.0

    comm = analyze_communication(answer_text, duration_seconds=duration_seconds)
    depth_score = min(100.0, (comm["word_count"] / 55.0) * 100.0)
    relevance_score = round(min(100.0, content_coverage * 0.65 + depth_score * 0.35), 1)
    structure_score = round(max(comm["star_score"], comm["clarity_score"] * 0.8), 1)

    cam = camera_metrics or {}
    presence_score = float(cam.get("presence_score", 78.0))
    presence_score = min(100.0, max(20.0, presence_score))

    overall_score = round(
        relevance_score * 0.45 + structure_score * 0.30 + comm["clarity_score"] * 0.15 + presence_score * 0.10,
        1,
    )

    rubric = {
        "relevance_and_depth": relevance_score,
        "structure_and_star": structure_score,
        "communication_clarity": comm["clarity_score"],
        "camera_presence": round(presence_score, 1),
        "matched_keywords": matched,
        "filler_count": comm["filler_count"],
        "wpm": comm["wpm"],
    }

    feedback_parts: list[str] = []
    if relevance_score >= 75:
        feedback_parts.append("Strong domain relevance and keyword coverage.")
    else:
        missing = [kw for kw in expected if kw not in matched][:4]
        feedback_parts.append(
            f"Deepen technical/domain specificity (consider addressing: {', '.join(missing)})."
            if missing
            else "Expand with concrete mechanisms and measurable tradeoffs."
        )
    if comm["filler_count"] > 2:
        feedback_parts.append(f"Watch filler words ({comm['filler_count']} detected).")
    if presence_score < 65:
        feedback_parts.append("Improve webcam lighting and center framing for stronger executive presence.")

    feedback = " ".join(feedback_parts)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO interview_answers (
                session_id, question_id, answer_text, duration_seconds,
                overall_score, rubric_json, camera_metrics_json, feedback, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                question_id,
                answer_text.strip(),
                duration_seconds,
                overall_score,
                json.dumps(rubric),
                json.dumps(cam),
                feedback,
                utc_now_iso(),
            ),
        )

        answered_count = conn.execute(
            "SELECT COUNT(DISTINCT question_id) AS cnt FROM interview_answers WHERE session_id = ?",
            (session_id,),
        ).fetchone()["cnt"]
        if answered_count >= len(questions):
            conn.execute("UPDATE interview_sessions SET status = 'completed' WHERE id = ?", (session_id,))

    record_module_attempt(
        db_path=db_path,
        module="webcam_interview",
        domain=row["domain"],
        score=overall_score,
        max_score=100.0,
        metadata={"session_id": session_id, "question_id": question_id, "round": question["round"]},
        user_id=user_id,
    )

    return {
        "session_id": session_id,
        "question_id": question_id,
        "round": question["round"],
        "overall_score": overall_score,
        "rubric": rubric,
        "feedback": feedback,
    }


def get_interview_session_report(db_path: str, session_id: str) -> dict[str, Any]:
    """Return full interview session metadata, per-question evaluations, and summary."""
    with get_connection(db_path) as conn:
        session = conn.execute(
            "SELECT id, domain, difficulty, candidate_name, questions_json, status, created_at FROM interview_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if not session:
            raise LookupError(f"Interview session '{session_id}' not found.")

        answers = conn.execute(
            """
            SELECT question_id, answer_text, duration_seconds, overall_score, rubric_json, camera_metrics_json, feedback, created_at
            FROM interview_answers
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

    questions = json.loads(session["questions_json"])
    q_lookup = {q["question_id"]: q for q in questions}

    evaluated_answers = []
    for a in answers:
        q_meta = q_lookup.get(a["question_id"], {})
        evaluated_answers.append(
            {
                "question_id": a["question_id"],
                "round": q_meta.get("round", "Interview"),
                "prompt": q_meta.get("prompt", ""),
                "answer_text": a["answer_text"],
                "duration_seconds": a["duration_seconds"],
                "overall_score": a["overall_score"],
                "rubric": json.loads(a["rubric_json"]),
                "camera_metrics": json.loads(a["camera_metrics_json"]),
                "feedback": a["feedback"],
                "created_at": a["created_at"],
            }
        )

    avg_score = (
        round(sum(item["overall_score"] for item in evaluated_answers) / len(evaluated_answers), 1)
        if evaluated_answers
        else 0.0
    )

    readiness_band = (
        "Interview Ready"
        if avg_score >= 80
        else "Strong Contender"
        if avg_score >= 65
        else "Developing — Keep Practicing"
    )

    return {
        "session_id": session["id"],
        "domain": session["domain"],
        "difficulty": session["difficulty"],
        "candidate_name": session["candidate_name"],
        "status": session["status"],
        "total_questions": len(questions),
        "answered_questions": len(evaluated_answers),
        "average_score": avg_score,
        "readiness_band": readiness_band,
        "answers": evaluated_answers,
        "created_at": session["created_at"],
    }


# ==============================================================================
# 10. REST API Blueprint
# ==============================================================================

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _db_path() -> str:
    return current_app.config["DB_PATH"]


def _json_body() -> dict[str, Any]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    return data


def login_required(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Require an authenticated user session for protected API routes."""

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any):
        uid = session.get("user_id")
        if not uid or not get_user_by_id(_db_path(), uid):
            return jsonify({"error": "Authentication required."}), 401
        return fn(*args, **kwargs)

    return wrapper


@api_bp.errorhandler(ValueError)
def handle_value_error(err: ValueError):
    return jsonify({"error": str(err)}), 400


@api_bp.errorhandler(PermissionError)
def handle_permission_error(err: PermissionError):
    return jsonify({"error": str(err)}), 401


@api_bp.errorhandler(LookupError)
def handle_lookup_error(err: LookupError):
    return jsonify({"error": str(err)}), 404


@api_bp.get("/health")
def health_check():
    """Health check endpoint reporting service and computer-vision readiness."""
    return jsonify(
        {
            "status": "ok",
            "service": "PrepVision AI Mock Interview Platform",
            "modules": 6,
            "vision_enabled": True,
        }
    )


@api_bp.get("/domains")
def api_list_domains():
    """Return supported career domains and available question counts."""
    return jsonify({"domains": list_domains()})


@api_bp.post("/auth/register")
def api_register():
    """Register a new user account and start an authenticated session."""
    data = _json_body()
    user = register_user(
        _db_path(),
        full_name=data.get("full_name", ""),
        email=data.get("email", ""),
        password=data.get("password", ""),
        preferred_domain=data.get("preferred_domain", "software_engineering"),
    )
    session["user_id"] = user["id"]
    return jsonify({"user": user}), 201


@api_bp.post("/auth/login")
def api_login():
    """Authenticate an existing user and create a session cookie."""
    data = _json_body()
    user = authenticate_user(
        _db_path(),
        email=data.get("email", ""),
        password=data.get("password", ""),
    )
    session["user_id"] = user["id"]
    return jsonify({"user": user})


@api_bp.post("/auth/logout")
def api_logout():
    """Clear the current user session."""
    session.clear()
    return jsonify({"status": "logged_out"})


@api_bp.get("/auth/me")
@login_required
def api_me():
    """Return the currently authenticated user profile."""
    user = get_user_by_id(_db_path(), session["user_id"])
    return jsonify({"user": user})


@api_bp.get("/dashboard")
@login_required
def api_dashboard():
    """Return aggregated readiness score, daily streak, and module performance."""
    domain = request.args.get("domain") or None
    summary = get_dashboard_summary(_db_path(), domain=domain, user_id=session["user_id"])
    return jsonify(summary)


@api_bp.get("/daily-quiz")
@login_required
def api_get_daily_quiz():
    """Fetch today's domain-tailored daily quiz."""
    domain = request.args.get("domain", "software_engineering")
    quiz_date = request.args.get("date") or None
    return jsonify(get_daily_quiz(_db_path(), domain=domain, quiz_date=quiz_date, user_id=session["user_id"]))


@api_bp.post("/daily-quiz/submit")
@login_required
def api_submit_daily_quiz():
    """Grade daily quiz answers and update streak."""
    data = _json_body()
    domain = data.get("domain", "software_engineering")
    answers = data.get("answers", {})
    quiz_date = data.get("date") or None
    result = submit_daily_quiz(
        _db_path(),
        domain=domain,
        answers=answers,
        quiz_date=quiz_date,
        user_id=session["user_id"],
    )
    return jsonify(result)


@api_bp.get("/aptitude/questions")
@login_required
def api_get_aptitude():
    """Fetch aptitude questions filtered by domain and optional category."""
    domain = request.args.get("domain", "software_engineering")
    category = request.args.get("category") or None
    questions = get_aptitude_questions(domain=domain, category=category)
    return jsonify({"domain": domain, "category": category or "all", "questions": questions})


@api_bp.post("/aptitude/submit")
@login_required
def api_submit_aptitude():
    """Evaluate aptitude test submission and return category breakdown."""
    data = _json_body()
    domain = data.get("domain", "software_engineering")
    answers = data.get("answers", {})
    time_spent = float(data.get("time_spent_seconds", 0.0))
    result = evaluate_aptitude(
        _db_path(),
        domain=domain,
        answers=answers,
        time_spent_seconds=time_spent,
        user_id=session["user_id"],
    )
    return jsonify(result)


@api_bp.get("/technical/challenges")
@login_required
def api_get_technical():
    """Fetch domain-specific technical knowledge challenges."""
    domain = request.args.get("domain", "software_engineering")
    challenges = get_technical_challenges(domain=domain)
    return jsonify({"domain": domain, "challenges": challenges})


@api_bp.post("/technical/evaluate")
@login_required
def api_evaluate_technical():
    """Evaluate a technical challenge answer against key concepts and rubric."""
    data = _json_body()
    challenge_id = data.get("challenge_id", "")
    answer_text = data.get("answer_text", "")
    selected_index = data.get("selected_index")
    result = evaluate_technical_answer(
        _db_path(),
        challenge_id=challenge_id,
        answer_text=answer_text,
        selected_index=selected_index,
        user_id=session["user_id"],
    )
    return jsonify(result)


@api_bp.get("/soft-skills/scenarios")
@login_required
def api_get_soft_skills():
    """Fetch behavioral and soft-skill coaching scenarios for a domain."""
    domain = request.args.get("domain", "software_engineering")
    scenarios = get_soft_skills_scenarios(domain=domain)
    return jsonify({"domain": domain, "scenarios": scenarios})


@api_bp.post("/soft-skills/evaluate")
@login_required
def api_evaluate_soft_skills():
    """Evaluate soft-skills response for STAR structure, filler words, and clarity."""
    data = _json_body()
    scenario_id = data.get("scenario_id", "")
    answer_text = data.get("answer_text", "")
    duration_seconds = float(data.get("duration_seconds", 0.0))
    result = evaluate_soft_skills_response(
        _db_path(),
        scenario_id=scenario_id,
        answer_text=answer_text,
        duration_seconds=duration_seconds,
        user_id=session["user_id"],
    )
    return jsonify(result)


@api_bp.post("/interview/start")
@login_required
def api_start_interview():
    """Start a new webcam mock interview session for the selected domain."""
    data = _json_body()
    domain = data.get("domain", "software_engineering")
    difficulty = data.get("difficulty", "mid")
    candidate_name = data.get("candidate_name", "Candidate")
    session_data = start_interview_session(
        _db_path(),
        domain=domain,
        difficulty=difficulty,
        candidate_name=candidate_name,
        user_id=session["user_id"],
    )
    return jsonify(session_data), 201


@api_bp.post("/interview/analyze-frame")
@login_required
def api_analyze_frame():
    """Analyze a webcam frame for lighting, focus, and framing presence."""
    data = _json_body()
    image_base64 = data.get("image_base64", "")
    metrics = analyze_webcam_frame(image_base64)
    return jsonify(metrics)


@api_bp.post("/interview/submit-answer")
@login_required
def api_submit_interview_answer():
    """Submit and grade an interview answer with optional webcam metrics."""
    data = _json_body()
    session_id = data.get("session_id", "")
    question_id = data.get("question_id", "")
    answer_text = data.get("answer_text", "")
    duration_seconds = float(data.get("duration_seconds", 0.0))
    camera_metrics = data.get("camera_metrics")
    result = submit_interview_answer(
        _db_path(),
        session_id=session_id,
        question_id=question_id,
        answer_text=answer_text,
        duration_seconds=duration_seconds,
        camera_metrics=camera_metrics,
        user_id=session["user_id"],
    )
    return jsonify(result)


@api_bp.get("/interview/sessions/<session_id>")
@login_required
def api_get_interview_session(session_id: str):
    """Retrieve complete interview session report and rubric feedback."""
    report = get_interview_session_report(_db_path(), session_id=session_id)
    return jsonify(report)


# ==============================================================================
# 11. Flask Application Factory, CORS & Standalone Runner
# ==============================================================================


def _allowed_origin(origin: str | None) -> str:
    """Allow file:// ('null'), local dev origins, and HTTPS frontend origins."""
    if not origin:
        return "*"
    if origin == "null" or origin.startswith(("http://localhost:", "http://127.0.0.1:", "https://")):
        return origin
    return "*"


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the standalone PrepVision Flask application."""
    templates_dir = BASE_DIR / "app" / "templates"
    static_dir = BASE_DIR / "app" / "static"
    app = Flask(
        __name__,
        template_folder=str(templates_dir) if templates_dir.exists() else None,
        static_folder=str(static_dir) if static_dir.exists() else None,
    )
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "prepvision-local-session-secret")
    app.config["DB_PATH"] = DEFAULT_DB_PATH
    app.config["JSON_SORT_KEYS"] = False
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    if test_config:
        app.config.update(test_config)

    init_db(app.config["DB_PATH"])
    app.register_blueprint(api_bp)

    serializer = URLSafeTimedSerializer(app.config["SECRET_KEY"], salt=TOKEN_SALT)

    @app.before_request
    def handle_preflight_and_bearer():
        if request.method == "OPTIONS":
            return make_response("", 204)

        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer ") and not session.get("user_id"):
            token = auth_header[len("Bearer ") :].strip()
            if token:
                try:
                    payload = serializer.loads(token, max_age=TOKEN_MAX_AGE_SECONDS)
                    uid = payload.get("user_id")
                    if isinstance(uid, int):
                        session["user_id"] = uid
                except (BadSignature, SignatureExpired):
                    pass
        return None

    @app.after_request
    def attach_cors_and_token(response: Response) -> Response:
        origin = request.headers.get("Origin")
        allow_origin = _allowed_origin(origin)
        response.headers["Access-Control-Allow-Origin"] = allow_origin
        if allow_origin != "*":
            response.headers["Access-Control-Allow-Credentials"] = "true"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Vary"] = "Origin"

        if (
            request.path in ("/api/auth/login", "/api/auth/register")
            and request.method == "POST"
            and response.status_code in (200, 201)
            and response.is_json
        ):
            payload = response.get_json(silent=True)
            if isinstance(payload, dict) and isinstance(payload.get("user"), dict):
                uid = payload["user"].get("id")
                if isinstance(uid, int):
                    payload["token"] = serializer.dumps({"user_id": uid})
                    response.set_data(json.dumps(payload))

        return response

    @app.get("/login")
    def login_page():
        uid = session.get("user_id")
        if uid and get_user_by_id(app.config["DB_PATH"], uid):
            return redirect(url_for("index"))
        if templates_dir.exists():
            return render_template("login.html")
        return serve_standalone_html()

    @app.get("/")
    def index():
        if templates_dir.exists():
            uid = session.get("user_id")
            user = get_user_by_id(app.config["DB_PATH"], uid) if uid else None
            if not user:
                session.clear()
                return redirect(url_for("login_page"))
            return render_template("index.html", user=user)
        standalone_path = BASE_DIR / "prepvision-frontend-standalone.html"
        if standalone_path.exists():
            return send_file(standalone_path)
        return jsonify(
            {
                "service": "PrepVision AI Backend",
                "status": "ok",
                "health": "/api/health",
                "domains": "/api/domains",
            }
        )

    @app.get("/standalone")
    def serve_standalone_html():
        standalone_path = BASE_DIR / "prepvision-frontend-standalone.html"
        if not standalone_path.exists():
            return {"error": "prepvision-frontend-standalone.html not found."}, 404
        return send_file(standalone_path)

    return app


app = create_app()

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    port = int(os.environ.get("PORT", "5051"))
    app.run(host=host, port=port, debug=False)
