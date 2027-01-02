terraform {
  required_version = ">= 1.6"
  required_providers {
    null = {
      source  = "hashicorp/null"
      version = "~> 3.2"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.30"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.15"
    }
  }
}

variable "cluster_name" {
  description = "Nom du cluster kind local"
  type        = string
  default     = "complaintiq"
}

variable "k8s_manifests" {
  description = "Répertoire des manifests K8s à appliquer"
  type        = string
  default     = "../k8s"
}

# ------------------------------------------------------------------ cluster
# kind n'a pas de provider Terraform officiel : on pilote le binaire via
# null_resource. C'est le pattern courant pour un labo local reproductible.

resource "null_resource" "kind_cluster" {
  triggers = {
    cluster_name = var.cluster_name
    kind_version = "v0.23.0"
  }

  provisioner "local-exec" {
    command = <<-EOT
      if ! kind get clusters | grep -qx "${var.cluster_name}"; then
        kind create cluster --name "${var.cluster_name}" --config kind-config.yaml
      fi
    EOT
    working_dir = "${path.module}/.."
  }
}

# ------------------------------------------------------------- kubeconfig
# Récupère le kubeconfig du cluster kind pour les providers kubernetes/helm.

data "external" "kubeconfig" {
  program = ["kind", "get", "kubeconfig", "--name", var.cluster_name]
  depends_on = [null_resource.kind_cluster]
}

provider "kubernetes" {
  host                   = "https://127.0.0.1:${data.external.kubeconfig.result.server_port}"
  client_certificate     = base64decode(data.external.kubeconfig.result.client_certificate)
  client_key             = base64decode(data.external.kubeconfig.result.client_key)
  cluster_ca_certificate = base64decode(data.external.kubeconfig.result.cluster_ca_certificate)
}

provider "helm" {
  kubernetes {
    host                   = "https://127.0.0.1:${data.external.kubeconfig.result.server_port}"
    client_certificate     = base64decode(data.external.kubeconfig.result.client_certificate)
    client_key             = base64decode(data.external.kubeconfig.result.client_key)
    cluster_ca_certificate = base64decode(data.external.kubeconfig.result.cluster_ca_certificate)
  }
}

# ---------------------------------------------------------------- manifests
# Les fichiers k8s/*.yaml sont multi-documents (---) : kubernetes_manifest
# n'accepte qu'un manifeste unique par ressource. Pour un labo local, on
# applique le dossier avec kubectl — idempotent et supporte le multi-doc.
resource "null_resource" "k8s_manifests" {
  triggers = {
    manifests_hash = sha1(join("", [
      for f in fileset(var.k8s_manifests, "*.yaml") :
      filesha1("${var.k8s_manifests}/${f}")
    ]))
  }

  provisioner "local-exec" {
    command = <<-EOT
      kind get kubeconfig --name "${var.cluster_name}" > "${path.module}/kind-kubeconfig.yaml"
      kubectl --kubeconfig "${path.module}/kind-kubeconfig.yaml" apply -f "${var.k8s_manifests}"
    EOT
  }

  depends_on = [null_resource.kind_cluster]
}

# ------------------------------------------------- monitoring via Helm
resource "helm_release" "kube_prometheus_stack" {
  name       = "kube-prometheus-stack"
  repository = "https://prometheus-community.github.io/helm-charts"
  chart      = "kube-prometheus-stack"
  version    = "58.0.0"
  namespace  = "monitoring"
  create_namespace = true

  set {
    name  = "grafana.adminPassword"
    value = "admin"
  }

  depends_on = [null_resource.kind_cluster]
}

output "cluster_name" { value = var.cluster_name }
output "kubectl_command" {
  value = "kind get kubeconfig --name ${var.cluster_name}"
}
