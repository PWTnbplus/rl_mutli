from __future__ import annotations

import csv
import hashlib
import traceback
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import re
import zipfile

DOCX_PATH = r"D:\2026fuchuang\要提交的文档\详细技术文档\大文档-有校验编码.docx"
OUTPUT_DIR = r"D:\2026fuchuang\要提交的文档\详细技术文档\check_for_repeat"

REPORT_TXT_NAME = "image_report.txt"
REPORT_CSV_NAME = "image_report.csv"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}

try:
    from PIL import Image, UnidentifiedImageError

    PILLOW_AVAILABLE = True
except Exception:
    Image = None
    UnidentifiedImageError = Exception
    PILLOW_AVAILABLE = False


def natural_sort_key(text: str) -> list[object]:
    """按自然顺序排序，避免 image10 排在 image2 前面。"""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def ensure_output_dir(output_dir: Path) -> None:
    """自动创建输出目录。"""
    output_dir.mkdir(parents=True, exist_ok=True)


def cleanup_previous_exports(output_dir: Path) -> list[str]:
    """
    清理上一次运行生成的 PNG/JPG/JPEG 导出文件和报告文件。
    只删除本脚本生成的结果，避免误删目录中的其他文件。
    """
    warnings: list[str] = []

    cleanup_patterns = ["image_*.png", "image_*.jpg", "image_*.jpeg"]
    for pattern in cleanup_patterns:
        for path in sorted(output_dir.glob(pattern)):
            if not path.is_file():
                continue
            try:
                path.unlink()
            except Exception as exc:
                warnings.append(f"删除旧文件失败: {path} | {exc}")

    for report_name in (REPORT_TXT_NAME, REPORT_CSV_NAME):
        report_path = output_dir / report_name
        if report_path.exists():
            try:
                report_path.unlink()
            except Exception as exc:
                warnings.append(f"删除旧报告失败: {report_path} | {exc}")

    return warnings


def collect_media_entries(docx_path: Path) -> tuple[list[str], list[str]]:
    """从 docx 中收集 word/media/ 下的所有媒体资源路径。"""
    warnings: list[str] = []
    media_entries: list[str] = []

    if not docx_path.exists():
        warnings.append(f"Word 文件不存在: {docx_path}")
        return media_entries, warnings

    if docx_path.suffix.lower() != ".docx":
        warnings.append(f"文件扩展名不是 .docx，但仍尝试按 zip 读取: {docx_path}")

    try:
        with zipfile.ZipFile(docx_path, "r") as zf:
            for name in zf.namelist():
                normalized = name.replace("\\", "/")
                if normalized.startswith("word/media/") and not normalized.endswith("/"):
                    media_entries.append(normalized)
    except zipfile.BadZipFile:
        warnings.append(f"文件不是有效的 docx/zip 格式，无法读取: {docx_path}")
    except PermissionError as exc:
        warnings.append(f"没有权限读取 Word 文件: {docx_path} | {exc}")
    except Exception as exc:
        warnings.append(f"读取 Word 文件失败: {docx_path} | {exc}")

    media_entries.sort(key=natural_sort_key)
    return media_entries, warnings


def is_allowed_image_extension(suffix: str) -> bool:
    """只允许 PNG/JPG/JPEG 参与导出与分析，扩展名判断不区分大小写。"""
    return suffix.lower() in ALLOWED_EXTENSIONS


def calculate_md5(image_bytes: bytes) -> str:
    """计算图片内容的 MD5 值。"""
    return hashlib.md5(image_bytes).hexdigest()


def read_image_size(image_bytes: bytes) -> tuple[str, str, str]:
    """
    读取图片像素宽高。
    返回: (width, height, format_name)
    若读取失败，则宽高为空字符串，格式尽量返回 Pillow 识别结果或 UNKNOWN。
    """
    if not PILLOW_AVAILABLE:
        return "", "", "UNKNOWN"

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            width, height = img.size
            format_name = (img.format or "UNKNOWN").upper()
            return str(width), str(height), format_name
    except (UnidentifiedImageError, OSError, ValueError):
        return "", "", "UNKNOWN"
    except Exception:
        return "", "", "UNKNOWN"


def export_images(docx_path: Path, output_dir: Path) -> tuple[list[dict], int, int, list[str]]:
    """
    重新从 docx 提取 PNG/JPG/JPEG 图片并生成明细记录。
    返回:
    - records: 实际导出的 PNG/JPG/JPEG 记录
    - total_media_count: word/media/ 下媒体文件总数
    - skipped_non_target_count: 跳过的非 PNG/JPG/JPEG 文件数量
    - warnings: 异常/提示信息
    """
    records: list[dict] = []
    warnings: list[str] = []

    media_entries, entry_warnings = collect_media_entries(docx_path)
    warnings.extend(entry_warnings)
    if not media_entries:
        return records, 0, 0, warnings

    total_media_count = len(media_entries)
    skipped_non_target_count = 0
    export_index = 1

    try:
        with zipfile.ZipFile(docx_path, "r") as zf:
            for internal_path in media_entries:
                suffix = Path(internal_path).suffix
                if not is_allowed_image_extension(suffix):
                    skipped_non_target_count += 1
                    continue

                export_name = f"image_{export_index:03d}{suffix.lower()}"
                save_path = output_dir / export_name

                try:
                    image_bytes = zf.read(internal_path)
                except KeyError:
                    warnings.append(f"压缩包中未找到资源: {internal_path}")
                    continue
                except Exception as exc:
                    warnings.append(f"读取压缩包资源失败: {internal_path} | {exc}")
                    continue

                try:
                    save_path.write_bytes(image_bytes)
                except Exception as exc:
                    warnings.append(f"保存图片失败: {save_path} | {exc}")
                    continue

                width, height, detected_format = read_image_size(image_bytes)
                format_name = detected_format if detected_format != "UNKNOWN" else suffix.lstrip(".").upper()

                records.append(
                    {
                        "index": export_index,
                        "export_name": export_name,
                        "internal_path": internal_path,
                        "format": format_name,
                        "file_size_bytes": len(image_bytes),
                        "md5": calculate_md5(image_bytes),
                        "width": width,
                        "height": height,
                        "save_path": str(save_path.resolve()),
                        "same_file_size_group_id": "",
                        "same_md5_group_id": "",
                    }
                )
                export_index += 1
    except zipfile.BadZipFile:
        warnings.append(f"文件不是有效的 docx/zip 格式，无法提取: {docx_path}")
    except Exception as exc:
        warnings.append(f"提取图片时发生异常: {exc}")

    if not PILLOW_AVAILABLE:
        warnings.append("当前环境未安装 Pillow，像素宽高将全部标记为空。")

    return records, total_media_count, skipped_non_target_count, warnings


def build_same_file_size_groups(records: list[dict]) -> dict[int, list[dict]]:
    """按文件字节大小完全一致分组，只保留重复组。"""
    groups: dict[int, list[dict]] = defaultdict(list)

    for record in records:
        groups[record["file_size_bytes"]].append(record)

    return {
        size: items for size, items in sorted(groups.items(), key=lambda item: item[0]) if len(items) >= 2
    }


def build_same_md5_groups(records: list[dict]) -> dict[str, list[dict]]:
    """按 MD5 完全一致分组，只保留重复组。"""
    groups: dict[str, list[dict]] = defaultdict(list)

    for record in records:
        groups[record["md5"]].append(record)

    return {
        md5_value: items
        for md5_value, items in sorted(groups.items(), key=lambda item: item[0])
        if len(items) >= 2
    }


def assign_group_ids(
    file_size_groups: dict[int, list[dict]],
    md5_groups: dict[str, list[dict]],
) -> None:
    """给文件大小重复组和 MD5 重复组分配组编号。"""
    for group_index, (_, items) in enumerate(file_size_groups.items(), start=1):
        group_id = f"SIZE{group_index:03d}"
        for record in items:
            record["same_file_size_group_id"] = group_id

    for group_index, (_, items) in enumerate(md5_groups.items(), start=1):
        group_id = f"MD5{group_index:03d}"
        for record in items:
            record["same_md5_group_id"] = group_id


def build_summary(
    records: list[dict],
    total_media_count: int,
    skipped_non_target_count: int,
    file_size_groups: dict[int, list[dict]],
    md5_groups: dict[str, list[dict]],
) -> dict:
    """汇总统计信息。"""
    success_count = sum(1 for record in records if record["width"] and record["height"])
    fail_count = len(records) - success_count

    return {
        "total_media_count": total_media_count,
        "skipped_non_target_count": skipped_non_target_count,
        "exported_image_count": len(records),
        "dimension_read_success": success_count,
        "dimension_read_fail": fail_count,
        "same_file_size_group_count": len(file_size_groups),
        "same_md5_group_count": len(md5_groups),
    }


def write_csv_report(records: list[dict], csv_path: Path) -> None:
    """生成 CSV 报告。"""
    fieldnames = [
        "index",
        "export_name",
        "internal_path",
        "format",
        "file_size_bytes",
        "md5",
        "width",
        "height",
        "save_path",
        "same_file_size_group_id",
        "same_md5_group_id",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def write_txt_report(
    txt_path: Path,
    records: list[dict],
    file_size_groups: dict[int, list[dict]],
    md5_groups: dict[str, list[dict]],
    summary: dict,
    warnings: list[str],
    docx_path: Path,
    output_dir: Path,
) -> None:
    """生成便于直接查看的 TXT 报告。"""
    lines: list[str] = []

    lines.append("Word 图片提取与文件大小/MD5 比对报告")
    lines.append("=" * 80)
    lines.append(f"Word 文件: {docx_path}")
    lines.append(f"输出目录: {output_dir}")
    lines.append("参与分析的格式: PNG / JPG / JPEG")
    lines.append("重复判断主规则: 文件字节大小完全一致")
    lines.append("增强校验规则: MD5 完全一致")
    lines.append("")

    lines.append("A. 所有已提取 PNG/JPG/JPEG 图片总表")
    lines.append("-" * 80)
    if records:
        for record in records:
            lines.append(f"[{record['index']:03d}] {record['export_name']}")
            lines.append(f"  原始 docx 内部路径: {record['internal_path']}")
            lines.append(f"  图片格式: {record['format']}")
            lines.append(f"  文件字节大小: {record['file_size_bytes']}")
            lines.append(f"  MD5: {record['md5']}")
            lines.append(f"  像素宽度: {record['width'] or '尺寸读取失败'}")
            lines.append(f"  像素高度: {record['height'] or '尺寸读取失败'}")
            lines.append(f"  完整保存路径: {record['save_path']}")
            lines.append(f"  same_file_size_group_id: {record['same_file_size_group_id'] or ''}")
            lines.append(f"  same_md5_group_id: {record['same_md5_group_id'] or ''}")
            lines.append("")
    else:
        lines.append("未提取到任何 PNG/JPG/JPEG 图片。")
        lines.append("")

    lines.append("B. 文件字节大小完全相同的分组")
    lines.append("-" * 80)
    if file_size_groups:
        for file_size, items in file_size_groups.items():
            group_id = items[0]["same_file_size_group_id"] if items else ""
            lines.append(f"[文件大小相同组] {file_size} bytes  ({group_id})")
            for record in items:
                lines.append(f"  - {record['export_name']} | 原始路径: {record['internal_path']} | MD5: {record['md5']}")
            lines.append("")
    else:
        lines.append("没有发现文件字节大小完全相同且出现次数 >= 2 的图片组。")
        lines.append("")

    lines.append("C. 文件内容完全相同（MD5 相同）的分组")
    lines.append("-" * 80)
    if md5_groups:
        for md5_value, items in md5_groups.items():
            group_id = items[0]["same_md5_group_id"] if items else ""
            lines.append(f"[内容完全相同组] {md5_value}  ({group_id})")
            for record in items:
                lines.append(
                    f"  - {record['export_name']} | 原始路径: {record['internal_path']} | 文件大小: {record['file_size_bytes']}"
                )
            lines.append("")
    else:
        lines.append("没有发现 MD5 完全相同且出现次数 >= 2 的图片组。")
        lines.append("")

    lines.append("D. 摘要统计")
    lines.append("-" * 80)
    lines.append(f"docx 中媒体文件总数: {summary['total_media_count']}")
    lines.append(f"跳过的非 PNG/JPG/JPEG 文件数量: {summary['skipped_non_target_count']}")
    lines.append(f"实际导出的 PNG/JPG/JPEG 数量: {summary['exported_image_count']}")
    lines.append(f"成功读取尺寸的图片数: {summary['dimension_read_success']}")
    lines.append(f"无法读取尺寸的图片数: {summary['dimension_read_fail']}")
    lines.append(f"文件字节大小重复组数量: {summary['same_file_size_group_count']}")
    lines.append(f"MD5 完全相同组数量: {summary['same_md5_group_count']}")
    lines.append("")

    if warnings:
        lines.append("附加提示 / 异常记录")
        lines.append("-" * 80)
        for item in warnings:
            lines.append(f"- {item}")
        lines.append("")

    txt_path.write_text("\n".join(lines), encoding="utf-8")


def print_terminal_summary(
    summary: dict,
    file_size_groups: dict[int, list[dict]],
    md5_groups: dict[str, list[dict]],
) -> None:
    """终端打印摘要信息。"""
    print("=" * 80)
    print("终端摘要")
    print("=" * 80)
    print(f"docx 中媒体文件总数: {summary['total_media_count']}")
    print(f"跳过的非 PNG/JPG/JPEG 文件数量: {summary['skipped_non_target_count']}")
    print(f"实际导出的 PNG/JPG/JPEG 数量: {summary['exported_image_count']}")
    print(f"成功读取尺寸的图片数: {summary['dimension_read_success']}")
    print(f"无法读取尺寸的图片数: {summary['dimension_read_fail']}")
    print(f"文件字节大小重复组数量: {summary['same_file_size_group_count']}")
    print(f"MD5 完全相同组数量: {summary['same_md5_group_count']}")
    print("")

    print("文件字节大小完全相同的分组:")
    if file_size_groups:
        for file_size, items in file_size_groups.items():
            print(f"[文件大小相同组] {file_size} bytes")
            for record in items:
                print(f"  - {record['export_name']}  ({record['internal_path']})")
    else:
        print("  没有发现文件字节大小完全相同且出现次数 >= 2 的图片组。")
    print("")

    print("文件内容完全相同（MD5 相同）的分组:")
    if md5_groups:
        for md5_value, items in md5_groups.items():
            print(f"[内容完全相同组] {md5_value}")
            for record in items:
                print(f"  - {record['export_name']}  ({record['internal_path']})")
    else:
        print("  没有发现 MD5 完全相同且出现次数 >= 2 的图片组。")
    print("=" * 80)


def save_reports(
    output_dir: Path,
    records: list[dict],
    file_size_groups: dict[int, list[dict]],
    md5_groups: dict[str, list[dict]],
    summary: dict,
    warnings: list[str],
    docx_path: Path,
) -> tuple[Path, Path]:
    """保存 TXT 和 CSV 报告。"""
    txt_path = output_dir / REPORT_TXT_NAME
    csv_path = output_dir / REPORT_CSV_NAME

    write_txt_report(
        txt_path=txt_path,
        records=records,
        file_size_groups=file_size_groups,
        md5_groups=md5_groups,
        summary=summary,
        warnings=warnings,
        docx_path=docx_path,
        output_dir=output_dir,
    )
    write_csv_report(records=records, csv_path=csv_path)
    return txt_path, csv_path


def main() -> None:
    docx_path = Path(DOCX_PATH)
    output_dir = Path(OUTPUT_DIR)
    warnings: list[str] = []

    try:
        ensure_output_dir(output_dir)
        warnings.extend(cleanup_previous_exports(output_dir))

        records, total_media_count, skipped_non_target_count, export_warnings = export_images(docx_path, output_dir)
        warnings.extend(export_warnings)

        file_size_groups = build_same_file_size_groups(records)
        md5_groups = build_same_md5_groups(records)
        assign_group_ids(file_size_groups, md5_groups)

        summary = build_summary(
            records=records,
            total_media_count=total_media_count,
            skipped_non_target_count=skipped_non_target_count,
            file_size_groups=file_size_groups,
            md5_groups=md5_groups,
        )

        txt_report_path, csv_report_path = save_reports(
            output_dir=output_dir,
            records=records,
            file_size_groups=file_size_groups,
            md5_groups=md5_groups,
            summary=summary,
            warnings=warnings,
            docx_path=docx_path,
        )

        print_terminal_summary(summary, file_size_groups, md5_groups)
        print("提取完成")
        print(f"报告保存位置: {txt_report_path} | {csv_report_path}")
        print(f"文件大小相同组数量: {summary['same_file_size_group_count']}")
        print(f"MD5 完全相同组数量: {summary['same_md5_group_count']}")
    except Exception as exc:
        print("程序运行过程中发生未预期异常，但脚本已捕获该异常。")
        print(f"异常信息: {exc}")
        print("详细堆栈如下：")
        print(traceback.format_exc())


if __name__ == "__main__":
    main()
