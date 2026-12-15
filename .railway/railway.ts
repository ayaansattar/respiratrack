import { defineRailway, github, project, service } from "railway/iac";

export default defineRailway(() => {
  const upload = process.env.RESPIRATRACK_RAILWAY_UPLOAD === "1";
  const respiratrack = service("respiratrack", {
    ...(upload ? {} : { source: github("ayaansattar/respiratrack", { branch: "feat/web-deployment" }) }),
    build: {
      builder: "DOCKERFILE",
      dockerfilePath: "Dockerfile",
    },
    healthcheck: "/health",
    healthcheckTimeout: 300,
    replicas: 1,
    deploy: {
      restartPolicyType: "ON_FAILURE",
      restartPolicyMaxRetries: 10,
    },
  });

  return project("RespiraTrack", { resources: [respiratrack] });
});
