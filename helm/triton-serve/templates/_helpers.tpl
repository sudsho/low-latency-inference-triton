{{/*
Common helpers for triton-serve chart.
*/}}
{{- define "triton-serve.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "triton-serve.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "triton-serve.labels" -}}
app.kubernetes.io/name: {{ include "triton-serve.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end -}}

{{- define "triton-serve.selectorLabels" -}}
app.kubernetes.io/name: {{ include "triton-serve.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
