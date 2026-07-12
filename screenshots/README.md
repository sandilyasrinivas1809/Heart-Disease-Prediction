# Screenshots for the final report

Capture these and drop them here with the exact filenames — the report
(`reports/REPORT.md`) references them by name.

| File | What to capture | How |
|---|---|---|
| `mlflow_runs.png` | Experiment runs comparison table | `mlflow ui --backend-store-uri sqlite:///mlflow.db` → experiment "heart-disease-prediction" |
| `mlflow_model_registry.png` | Registered model with version | MLflow UI → Models → heart-disease-classifier |
| `ci_pipeline_green.png` | Successful workflow: 3 jobs + artifacts list | GitHub → Actions → any green CI run |
| `ci_pipeline_red.png` | Failing run blocking the train job | Push a deliberately broken test to a throwaway branch |
| `docker_run_predict.png` | `docker ps` (healthy) + curl /predict response | `docker run -d -p 8000:8000 heart-disease-api` then curl |
| `swagger_ui.png` | Interactive API docs | http://localhost:8000/docs |
| `k8s_pods_svc.png` | 2 pods Running + LoadBalancer service | `kubectl get pods,svc -l app=heart-disease-api` |
| `k8s_predict_curl.png` | Prediction through the LoadBalancer | `curl -X POST http://localhost/predict ... -d @sample_input.json` |
| `k8s_self_healing.png` | Pod recreated after deletion | `kubectl delete pod <name>` then `kubectl get pods` |
| `grafana_dashboard.png` | Monitoring dashboard under load | `docker compose up -d` → http://localhost:3000 (admin/admin), fire a few predictions first |
| `prometheus_targets.png` | API scrape target "UP" | http://localhost:9090/targets |
