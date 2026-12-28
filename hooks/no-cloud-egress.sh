#!/usr/bin/env bash
# PreToolUse(Bash): enforce memTREE's local-first invariant on shell egress.
#
# This mirrors `memtree.netutil.endpoint_is_local` / `allow_hosts` (decision 25) rather
# than denying by hostname:
#   ALLOW  loopback only: localhost, 127.0.0.0/8, ::1 (this machine, nothing else)
#          + any host in the configured allowlist (MEMTREE_ALLOW_HOSTS, comma and/or
#            space separated, and the hosts of MEMTREE_LLM_ENDPOINT / OLLAMA_URL /
#            MEMTREE_EMBED_URL).
#   BLOCK  outbound http(s) to any other host: the LAN (RFC1918, 100.64/10) included,
#          0.0.0.0, IMDS 169.254.169.254, *.local and names like 127.0.0.1.nip.io.
#
# The authoritative guard is the runtime (assert_endpoint_allowed + test_socket_egress);
# this hook is defense-in-depth for obvious `curl`/`wget`-style commands. It never
# blanket-blocks a provider by name — a *configured* endpoint is always allowed.
set -u
payload="$(cat)"

# Candidate scheme URLs in the command text (brackets for IPv6). No URL => nothing to police.
urls="$(printf '%s' "$payload" | grep -Eio 'https?://[][a-z0-9._:@-]+' || true)"
[ -z "$urls" ] && exit 0

host_of() {                     # strip scheme, path, userinfo, port -> bare host
  local u="${1#*://}"; u="${u%%/*}"; u="${u##*@}"
  case "$u" in
    \[*) u="${u#\[}"; u="${u%%\]*}" ;;   # [v6]:port -> v6
    *)   u="${u%%:*}" ;;
  esac
  printf '%s' "$u"
}

loopback_v4='^127(\.[0-9]{1,3}){3}$'   # an IP literal, so 127.0.0.1.nip.io is not one
is_local_host() {
  [ "$1" = localhost ] || [ "$1" = ::1 ] || [[ $1 =~ $loopback_v4 ]]
}

# Configured allowlist of external hosts explicitly opted into.
allow=""
for v in "${MEMTREE_ALLOW_HOSTS:-}" "${MEMTREE_LLM_ENDPOINT:-}" "${OLLAMA_URL:-}" "${MEMTREE_EMBED_URL:-}"; do
  [ -n "$v" ] || continue
  for tok in ${v//,/ }; do allow="$allow $(host_of "$tok")"; done
done

while IFS= read -r u; do
  [ -n "$u" ] || continue
  host="$(host_of "$u")"
  is_local_host "$host" && continue
  ok=0
  for a in $allow; do [ "$host" = "$a" ] && ok=1 && break; done
  [ "$ok" = 1 ] && continue
  echo "memTREE: outbound egress to '$host' blocked (local-first: only this machine is local)." >&2
  echo "  Allow it explicitly:  export MEMTREE_ALLOW_HOSTS=\"$host\"   (a LAN host needs this too)." >&2
  exit 2   # block
done <<< "$urls"

exit 0
