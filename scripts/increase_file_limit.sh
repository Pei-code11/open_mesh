#!/bin/bash
# 增加系统文件句柄限制的脚本
# 用于解决 "Too many open files" 错误

echo "当前文件句柄限制："
ulimit -n

echo ""
echo "尝试增加文件句柄限制..."

# 获取当前限制
CURRENT_LIMIT=$(ulimit -n)
echo "当前限制: $CURRENT_LIMIT"

# 尝试设置为 65536（通常足够）
NEW_LIMIT=65536

# 设置软限制
ulimit -Sn $NEW_LIMIT 2>/dev/null || echo "⚠️  无法设置软限制，可能需要 root 权限"

# 设置硬限制（需要 root 权限）
if [ "$EUID" -eq 0 ]; then
    ulimit -Hn $NEW_LIMIT
    echo "✅ 已设置硬限制为 $NEW_LIMIT"
else
    echo "ℹ️  需要 root 权限来设置硬限制"
    echo "   可以运行: sudo ulimit -Hn $NEW_LIMIT"
fi

echo ""
echo "新的文件句柄限制："
ulimit -n

echo ""
echo "如果需要在系统级别永久设置，请编辑 /etc/security/limits.conf："
echo "  * soft nofile 65536"
echo "  * hard nofile 65536"
echo ""
echo "然后重新登录或运行: sudo sysctl -p"

