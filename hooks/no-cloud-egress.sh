#!/usr/bin/env bash
# PreToolUse(Bash): enforce memTREE's local-first invariant on shell egress.
#
# This mirrors `memtree.llm._endpoint_is_local` rather than denying by hostname:
#   ALLOW  loopback / RFC1918 / link-local / CGNAT (Tailscale 100.64.0.0/10) / *.local
#          + any host in the configured allowlist (MEMTREE_ALLOW_HOSTS, and the hosts of
#            MEMTREE_LLM_ENDPOINT / OLLAMA_URL / MEMTREE_EMBED_URL).
#   BLOCK  outbound http(s) to any other host.
#
# The authoritative guard is the runtime (_endpoint_is_local + test_socket_egress);
# this hook is defense-in-depth for obvious `curl`/`wget`-style commands. It never
# blanket-blocks a provider by name — a *configured* endpoint is always allowed.
set -u
payload="$(cat)"

# Candidate scheme URLs in the command text. No URL => nothing to police.
urls="$(printf '%s' "$payload" | grep -Eio 'https?://[a-z0-9._:@-]+' || true)"
[ -z "$urls" ] && exit 0

host_of() {                     # strip scheme, path, userinfo, port -> bare host
  local u="${1#*://}"; u="${u%%/*}"; u="${u##*@}"; u="${u%%:*}"
  printf '%s' "$u"
}

is_local_host() {
  case "$1" in
    localhost|127.*|0.0.0.0|::1|"[::1]")                       return 0 ;;
    10.*|192.168.*)                                            return 0 ;;
    172.1[6-9].*|172.2[0-9].*|172.3[0-1].*)                    return 0 ;;  # 172.16/12
    169.254.*)                                                 return 0 ;;  # link-local
    100.6[4-9].*|100.[7-9][0-9].*|100.1[0-1][0-9].*|100.12[0-7].*) return 0 ;;  # 100.64/10
    *.local)                                                   return 0 ;;  # mDNS
  esac
  return 1
}

# Configured allowlist of external hosts explicitly opted into.
allow=""
for v in "${MEMTREE_ALLOW_HOSTS:-}" "${MEMTREE_LLM_ENDPOINT:-}" "${OLLAMA_URL:-}" "${MEMTREE_EMBED_URL:-}"; do
  [ -n "$v" ] || continue
  for tok in $v; do allow="$allow $(host_of "$tok")"; done
done

while IFS= read -r u; do
  [ -n "$u" ] || continue
  host="$(host_of "$u")"
  is_local_host "$host" && continue
  ok=0
  for a in $allow; do [ "$host" = "$a" ] && ok=1 && break; done
  [ "$ok" = 1 ] && continue
  echo "memTREE: outbound egress to '$host' blocked (local-first)." >&2
  echo "  Allow it explicitly:  export MEMTREE_ALLOW_HOSTS=\"$host\"   (or use a local/RFC1918 endpoint)." >&2
  exit 2   # block
done <<< "$urls"

exit 0
