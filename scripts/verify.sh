#!/usr/bin/env bash
# scripts/verify.sh - 一键全量验证
#
# 用法：
#   bash scripts/verify.sh              # 完整验证（Maven + 测试 + 跑所有 example）
#   bash scripts/verify.sh --javac-only # 零依赖验证（只用 javac，不用 Maven、不用网络）
#
# 退出码：
#   0  全部通过
#   1  有步骤失败

set -u
cd "$(dirname "$0")/.." || exit 1

ROOT=$(pwd)
OUT="$ROOT/out-verify"
JAVAC_ONLY=0
[ "${1:-}" = "--javac-only" ] && JAVAC_ONLY=1

FAIL=0
step() { printf '\n\033[1;36m━━━ %s ━━━\033[0m\n' "$1"; }
ok()   { printf '\033[0;32m  ✓ %s\033[0m\n' "$1"; }
bad()  { printf '\033[0;31m  ✗ %s\033[0m\n' "$1"; FAIL=1; }

MODULES="core attention moe model train harness"
MAIN_DIRS=""
for m in $MODULES; do
  case "$m" in
    harness) MAIN_DIRS="$MAIN_DIRS modules/agent-harness/src/main/java" ;;
    *)       MAIN_DIRS="$MAIN_DIRS modules/deepseek-$m/src/main/java" ;;
  esac
done

# ---------------------------------------------------------------- 零依赖编译
step "1/4 编译核心模块（javac，零第三方依赖）"
rm -rf "$OUT/core"
mkdir -p "$OUT/core"
if javac -encoding UTF-8 -d "$OUT/core" $(find $MAIN_DIRS -name '*.java') 2>"$OUT/javac.log"; then
  ok "核心模块编译通过"
else
  bad "核心模块编译失败"
  head -20 "$OUT/javac.log"
fi

if [ "$JAVAC_ONLY" = "1" ]; then
  step "2/4 编译 examples（javac）"
  mkdir -p "$OUT/ex"
  if javac -encoding UTF-8 -cp "$OUT/core" -d "$OUT/ex" examples/*.java 2>"$OUT/javac_ex.log"; then
    ok "examples 编译通过"
  else
    bad "examples 编译失败"
    head -20 "$OUT/javac_ex.log"
  fi

  step "3/4 运行 examples"
  EX_FAIL=0
  for f in examples/Example*.java; do
    name=$(basename "$f" .java)
    if java -cp "$OUT/core:$OUT/ex" "io.github.flyfire1987.deepseek.examples.$name" >"$OUT/$name.out" 2>&1; then
      ok "$name"
    else
      bad "$name 运行失败"
      tail -5 "$OUT/$name.out"
      EX_FAIL=1
    fi
  done

  step "4/4 结果"
  if [ "$FAIL" = "0" ]; then
    echo "  零依赖验证全部通过 ✓"
    exit 0
  fi
  echo "  有步骤失败 ✗"
  exit 1
fi

# ---------------------------------------------------------------- Maven 构建
step "2/4 Maven 编译 + 测试"
if command -v mvn >/dev/null 2>&1; then
  if mvn -B -q clean test >"$OUT/mvn.log" 2>&1; then
    TOTAL=$(grep -hoE 'Tests run: [0-9]+' modules/*/target/surefire-reports/*.txt 2>/dev/null \
            | awk '{s+=$3} END {print s+0}')
    ok "Maven 测试通过（共 $TOTAL 个测试）"
  else
    bad "Maven 测试失败"
    grep -E 'ERROR|FAIL|Tests run' "$OUT/mvn.log" | head -20
  fi
else
  bad "找不到 mvn，跳过 Maven 步骤（可先用 --javac-only）"
fi

# ---------------------------------------------------------------- examples
step "3/4 编译并运行 examples"
if [ -d "$OUT/core" ] && [ -d "$OUT/core/dev" ]; then
  mkdir -p "$OUT/ex"
  if javac -encoding UTF-8 -cp "$OUT/core" -d "$OUT/ex" examples/*.java 2>"$OUT/javac_ex.log"; then
    ok "examples 编译通过"
    for f in examples/Example*.java; do
      name=$(basename "$f" .java)
      if java -cp "$OUT/core:$OUT/ex" "io.github.flyfire1987.deepseek.examples.$name" >"$OUT/$name.out" 2>&1; then
        ok "$name"
      else
        bad "$name 运行失败"
        tail -5 "$OUT/$name.out"
      fi
    done
  else
    bad "examples 编译失败"
    head -20 "$OUT/javac_ex.log"
  fi
else
  bad "核心类未编译，跳过 examples"
fi

# ---------------------------------------------------------------- 依赖检查
step "4/4 核心模块零第三方依赖检查"
VIOLATION=0
for m in $MODULES; do
  case "$m" in
    harness) dir="modules/agent-harness" ;;
    *)       dir="modules/deepseek-$m" ;;
  esac
  # 只看 main 源码的 import，test 允许用 JUnit
  imports=$(grep -rhoE '^import [a-z][a-zA-Z0-9_.]*' "$dir/src/main/java" 2>/dev/null \
            | sed 's/^import //' | grep -vE '^(java|javax)\.' | sort -u)
  if [ -n "$imports" ]; then
    bad "$dir 存在第三方 import："
    echo "$imports" | sed 's/^/      /'
    VIOLATION=1
  fi
done
[ "$VIOLATION" = "0" ] && ok "核心模块无第三方运行时依赖"

echo
if [ "$FAIL" = "0" ]; then
  printf '\033[0;32m全部验证通过 ✓\033[0m\n'
  exit 0
fi
printf '\033[0;31m有步骤失败 ✗\033[0m\n'
exit 1
