"""Curated questions anchored to three source documents per history."""

from datetime import date as Date
from datetime import timedelta


def add_histories(changed, make, chunks, metadata, relationships, date, DOC, HY):
    # Hard cases use two distinct tasks per history. Numbers select immutable corpus chunks.
    def history(root, domain, first, last, doc, hybrid):
        ids = [root]
        for prefix in (first, last):
            (match,) = [key for key in impacts[root] if key.startswith(prefix)]
            ids.append(match)
        dates = [date(metadata[t]["ngay_co_hieu_luc"]) for t in ids]
        assert dates[0] < dates[1] < dates[2]
        expiry = date(metadata[root]["ngay_het_hieu_luc"])
        day = (Date.fromisoformat(dates[-1]) + timedelta(days=1)).isoformat()
        for route, (question, summary, original, middle, latest) in zip(
            (DOC, HY), (doc, hybrid), strict=True
        ):
            groups = []
            text = [summary]
            for t, nums in zip(ids, (original, middle, latest), strict=True):
                pieces = [chunks[t][n] for n in nums]
                assert all(
                    c["chunk_id"].startswith(f"{t}_{n:06}_")
                    for n, c in zip(nums, pieces, strict=True)
                )
                groups.append(pieces)
                text.append(
                    f"{metadata[t]['so_ky_hieu']} ({date(metadata[t]['ngay_co_hieu_luc'])})\n"
                    + "\n".join(c["content_text"] for c in pieces)
                )
            make(
                root,
                question,
                day,
                domain,
                groups,
                "\n".join(text),
                route == HY,
                hard=True,
            )
            if expiry and day > expiry:
                changed[-1]["expected_validity"] = {root: "HET_HIEU_LUC_TOAN_BO"}

    impacts = {}
    for edge in relationships:
        if edge["relationship"] in {"Sửa đổi, bổ sung", "Bãi bỏ", "Thay thế"}:
            impacts.setdefault(edge["other_doc_id"], set()).add(edge["doc_id"])

    def mining(doc, hybrid):
        history("179258", "lao_dong", "185893", "c38d4c8", doc, hybrid)

    mining(
        (
            "Đối chiếu khoản 4 Điều 3 và tiêu đề khoản 2 Điều 5 Thông tư 43/2025/TT-BCT qua hai lần sửa đổi. Chỉ huy trưởng công trường được xếp vào nhóm nào và tiêu đề mới liệt kê những chức danh nào?",
            "Bản tháng 12 gộp chỉ huy trưởng công trường vào khái niệm Quản đốc. Tiêu đề tháng 5 nêu trưởng phòng, quản đốc và trưởng ca.",
            [6, 28],
            [1],
            [26],
        ),
        (
            "Ở mỏ hầm lò, ai giao việc cho trưởng ca và phạm vi trách nhiệm của người này kéo dài bao lâu? So sánh định nghĩa ban đầu, bản cuối năm 2025 và việc ghi tên trưởng ca trong nhóm huấn luyện từ tháng 5/2026.",
            "Trưởng ca quản lý trong một ca theo phân công của Quản đốc. Tiêu đề nhóm huấn luyện tháng 5 ghi rõ cả trưởng ca.",
            [7, 28],
            [1, 2],
            [26],
        ),
    )
    mining(
        (
            "Theo Điều 3 và khoản 3 Điều 7 Thông tư 43/2025/TT-BCT, đối chiếu cách xác định Quản đốc qua lần sửa đầu tiên và hai thời hạn thông báo, tổ chức kiểm tra huấn luyện trước và sau lần sửa kế tiếp.",
            "Định nghĩa mới nêu cả chỉ huy trưởng công trường. Hai thời hạn lần lượt giảm từ 5 và 7 xuống 3 và 3 ngày làm việc.",
            [6, 60, 61],
            [1],
            [27, 28, 29],
        ),
        (
            "Một trưởng ca mỏ hầm lò cần kiểm tra huấn luyện an toàn. Qua các thay đổi cuối 2025 và tháng 5/2026, trưởng ca được định nghĩa thế nào và thời hạn từ lúc nhận đủ hồ sơ đến thông báo kế hoạch, rồi từ thông báo đến kiểm tra thay đổi ra sao?",
            "Trưởng ca phụ trách một ca theo phân công của Quản đốc. Khâu thông báo giảm từ 5 xuống 3 ngày làm việc, khâu tổ chức từ 7 xuống 3.",
            [7, 60, 61],
            [1, 2],
            [27, 28, 29],
        ),
    )
    mining(
        (
            "Đối chiếu Điều 7 và Điều 8 Thông tư 43/2025/TT-BCT qua hai lần sửa đổi. Phân biệt căn cứ kiểm tra định kỳ thiết bị với thời hạn cấp giấy chứng nhận huấn luyện sau khi kết thúc kiểm tra.",
            "Kiểm tra định kỳ thiết bị theo quy chuẩn kỹ thuật an toàn. Thời hạn cấp giấy sau kiểm tra giảm từ 5 xuống 3 ngày làm việc.",
            [65, 75],
            [4, 5],
            [30],
        ),
        (
            "Doanh nghiệp mỏ hầm lò cần theo dõi kiểm tra định kỳ thiết bị và cấp lại giấy chứng nhận huấn luyện bị mất. Quy định bổ sung cuối 2025 và thay đổi tháng 5/2026 tác động thế nào tới hai việc này so với bản ban đầu?",
            "Kiểm tra định kỳ được bổ sung theo quy chuẩn kỹ thuật an toàn. Thời hạn cấp lại khi đủ hồ sơ giảm từ 3 xuống 2 ngày làm việc.",
            [68, 71, 75],
            [4, 5],
            [31],
        ),
    )
    mining(
        (
            "So sánh khoản 7 và khoản 8 Điều 7 Thông tư 43/2025/TT-BCT ở bản gốc và bản tháng 5/2026. Với chức danh Trưởng ca đã được định nghĩa lại cuối năm 2025, thời hạn cấp lại và thu hồi giấy chứng nhận khác nhau thế nào về mốc tính?",
            "Cấp lại tính từ khi nhận đủ hồ sơ hợp lệ, thu hồi tính từ khi nhận đề nghị. Cả hai giảm từ 3 xuống 2 ngày làm việc. Trưởng ca phụ trách một ca theo phân công của Quản đốc.",
            [7, 71, 74],
            [1, 2],
            [31, 32],
        ),
        (
            "Một đơn vị khai thác hầm lò muốn kiểm tra lại giấy huấn luyện của chỉ huy trưởng công trường. Theo các thay đổi cuối 2025 và tháng 5/2026, người này thuộc chức danh nào, trường hợp nào bị thu hồi giấy và thời hạn ra quyết định thay đổi thế nào?",
            "Chỉ huy trưởng công trường được nêu trong định nghĩa Quản đốc. Căn cứ thu hồi nằm ở khoản 8. Thời hạn từ khi nhận đề nghị giảm từ 3 còn 2 ngày làm việc.",
            [6, 72, 74],
            [1],
            [32],
        ),
    )
    mining(
        (
            "Từ Thông tư 43/2025/TT-BCT và hai lần sửa đổi, so sánh kiểm tra định kỳ theo Điều 8 với thủ tục xếp loại mỏ theo Điều 9. Mốc xử lý khi đủ tài liệu xếp loại thay đổi thế nào?",
            "Kiểm tra định kỳ theo quy chuẩn được bổ sung ở Điều 8. Ở Điều 9, mốc khi nhận đủ tài liệu hợp lệ giảm từ 7 xuống 3 ngày làm việc.",
            [75, 94, 106],
            [4, 5],
            [34],
        ),
        (
            "Mỏ hầm lò vừa đưa thiết bị vào vận hành vừa cần xếp loại nguy hiểm do khí mêtan. Đối chiếu các mốc xử lý hồ sơ đầy đủ ban đầu với tháng 5/2026 và cho biết quy định kiểm tra định kỳ bổ sung giữa hai thời điểm có cùng căn cứ hay không.",
            "Hai thủ tục khi đủ tài liệu đều chuyển từ 7 xuống 3 ngày làm việc. Riêng kiểm tra định kỳ thiết bị căn cứ quy chuẩn kỹ thuật an toàn.",
            [75, 93, 94, 106],
            [4, 5],
            [33, 34],
        ),
    )

    def hanoi(doc, hybrid):
        history("184171", "dat_dai", "185071", "5d5c360", doc, hybrid)

    hanoi(
        (
            "Theo khoản 3 Điều 6 Nghị quyết 69/2025/NQ-HĐND Hà Nội, đối tượng không mua nhà tái định cư được mô tả thế nào trước và sau sửa đổi tháng 12? Văn bản nào sau đó thay thế cả nghị quyết đã sửa đổi?",
            "Bản sửa đổi nêu rõ người đủ điều kiện bố trí tái định cư nhưng không có nhu cầu mua. Nghị quyết 66/2026 thay thế Nghị quyết 69 đã được sửa đổi bởi Nghị quyết 89.",
            [27],
            [2],
            [131],
        ),
        (
            "Tại Hà Nội, người bị thu hồi đất để chỉnh trang đô thị không đủ điều kiện tái định cư nhưng khó khăn về nhà ở được bổ sung lựa chọn nào so với quy định ban đầu? Sau tháng 6/2026 có thể tiếp tục chỉ dựa vào nghị quyết cũ không?",
            "Khoản 4 bổ sung lựa chọn mua, thuê hoặc thuê mua nhà ở xã hội cho nhóm này. Nghị quyết đã sửa đổi bị thay thế từ tháng 7.",
            [27],
            [3],
            [131],
        ),
    )
    hanoi(
        (
            "Đối chiếu Điều 6 Nghị quyết 69/2025/NQ-HĐND Hà Nội với Nghị quyết 89/2025 và văn bản thay thế tháng 7/2026. Khoản nào được viết lại, khoản nào được bổ sung và nhóm nào có thêm lựa chọn thuê nhà ở xã hội?",
            "Khoản 3 được sửa và khoản 4 được bổ sung. Khoản 4 nêu cả hình thức thuê cho người không đủ điều kiện tái định cư, có khó khăn về nhà ở. Nghị quyết 66/2026 thay thế văn bản đã sửa.",
            [27],
            [2, 3],
            [131],
        ),
        (
            "Khi thu hồi đất chỉnh trang đô thị ở Hà Nội, hãy đối chiếu cơ chế ưu tiên ban đầu với quy định về bốc thăm và điều kiện nhà ở cho hai nhóm đủ và không đủ điều kiện tái định cư sau tháng 12/2025. Căn cứ nào chấm dứt việc áp dụng văn bản cũ?",
            "Hai nhóm quy định tại khoản 3 sửa đổi và khoản 4 bổ sung đều không phải bốc thăm và được miễn điều kiện về nhà ở theo nội dung từng khoản. Nghị quyết 66/2026 thay thế nghị quyết cũ.",
            [27],
            [2, 3],
            [131],
        ),
    )

    def laocai(doc, hybrid):
        history("179348", "moi_truong", "6638ff8", "a23e05c", doc, hybrid)

    laocai(
        (
            "Trong Quyết định 58/2025/QĐ-UBND Lào Cai, Điều 1 thay tên sở như thế nào và Điều 6 quy định gì về lập kế hoạch cây xanh? Xác định riêng văn bản bãi bỏ từng điều trong năm 2026.",
            "Điều 1 đổi tên Sở Tài nguyên và Môi trường thành Sở Nông nghiệp và Môi trường. Điều 6 nêu kế hoạch hằng năm. Hai điều lần lượt bị bãi bỏ theo Quyết định 36 và 65.",
            [2, 51, 52],
            [8],
            [5],
        ),
        (
            "Tại Lào Cai, việc đổi cụm từ cấp huyện thành cấp xã trong quy định về nhà ở và nhiệm vụ vận động người dân bảo vệ cây xanh đô thị có còn cùng căn cứ cũ vào cuối tháng 8/2026 không? Nêu nội dung ban đầu và thứ tự bãi bỏ.",
            "Điều 1 về các cụm từ trong quy định nhà ở bị bãi bỏ tháng 6, Điều 6 về cây xanh bị bãi bỏ tháng 8. Không thể tiếp tục chỉ viện dẫn hai điều đó.",
            [3, 50],
            [8],
            [5],
        ),
    )
    laocai(
        (
            "So sánh hai mốc bãi bỏ Điều 1 và Điều 6 Quyết định 58/2025/QĐ-UBND Lào Cai. Điều nào từng thay địa danh Sa Pa và điều nào từng giao việc đề xuất chủng loại cây, hoa mới? Có giai đoạn nào chỉ một trong hai điều đã bị bãi bỏ?",
            "Điều 1 sửa địa danh Sa Pa, Điều 6 quy định việc đề xuất cây, hoa. Từ 07/06 đến trước 26/08/2026, chỉ Điều 1 trong hai điều đã bị bãi bỏ.",
            [4, 51, 53],
            [8],
            [5],
        ),
        (
            "Ở Lào Cai, quy định loại bỏ từ thị trấn trong văn bản về nhà ở và quy định đổi tên điều về trách nhiệm quản lý cây xanh đô thị đã bị bãi bỏ cùng ngày hay khác ngày? Trích nội dung cũ và xác định từng mốc.",
            "Việc bỏ từ thị trấn thuộc Điều 1 bị bãi bỏ ngày 07/06/2026. Việc sửa tên điều về trách nhiệm quản lý cây xanh thuộc Điều 6 bị bãi bỏ ngày 26/08/2026.",
            [5, 49],
            [8],
            [5],
        ),
    )
    history(
        "178395",
        "dat_dai",
        "182483",
        "ed1abeb",
        (
            "Đối chiếu Quyết định 17/2025/QĐ-UBND Cao Bằng với văn bản sửa đổi tháng 9/2025 và quy định tháng 8/2026. Văn bản ban đầu có hiệu lực khi nào, nội dung tại điểm a khoản 3 Điều 3 được sửa ra sao và cả hai quyết định hết hiệu lực khi nào?",
            "Quyết định 17 có hiệu lực ngày 18/06/2025. Quyết định 45 sửa nội dung về bảng giá đất theo khu vực, vị trí. Quyết định 46 làm hết hiệu lực cả hai quyết định.",
            [3],
            [1],
            [6, 7, 8],
        ),
        (
            "Ở Cao Bằng, dự toán kinh phí định giá đất đã được quyết định trước khi định mức tháng 6/2025 có hiệu lực được xử lý thế nào? Lần sửa tháng 9 tác động bảng định mức lao động nào, và đến tháng 8/2026 hai văn bản cũ còn hiệu lực không?",
            "Dự toán đã quyết định trước mốc ban đầu theo điều khoản chuyển tiếp. Lần sửa thay Điều 4 về định mức lao động, Bảng 04. Quyết định 46 chấm dứt hiệu lực cả hai văn bản.",
            [3, 4],
            [2],
            [6, 7, 8],
        ),
    )
    history(
        "180195",
        "lao_dong",
        "182967",
        "9ac2a70",
        (
            "Phạm vi khoản 1 Điều 1 Nghị quyết 68/2025/NQ-HĐND Quảng Ninh về thu dịch vụ giáo dục được sửa ra sao, và nghị quyết nào bãi bỏ cả bản gốc và bản sửa đổi từ ngày nào?",
            "Nghị quyết 80 sửa phạm vi khoản 1 Điều 1. Nghị quyết 10/2026 bãi bỏ hai văn bản từ ngày 28/04/2026.",
            [1],
            [2],
            [3, 4, 5],
        ),
        (
            "Tại Quảng Ninh, học sinh nào thuộc phạm vi áp dụng danh mục thu dịch vụ hỗ trợ giáo dục công lập năm 2025, hai mục phụ lục nào được sửa trong tháng 10 và danh mục cũ có còn căn cứ sau tháng 4/2026 không?",
            "Đối tượng gồm trẻ mầm non, học sinh phổ thông và học viên giáo dục thường xuyên tại cơ sở công lập. Mục 6 và 7 được sửa trước khi cả hai nghị quyết bị bãi bỏ.",
            [2, 3],
            [3],
            [3, 4, 5],
        ),
    )
    history(
        "185254",
        "xu_phat_hanh_chinh",
        "186426",
        "187063",
        (
            "Đối chiếu Điều 66 và Điều 67 Nghị định 282/2025/NĐ-CP. Mỗi điều từng sửa nội dung nào và lần lượt bị bãi bỏ bởi văn bản nào vào tháng 3 và tháng 4/2026?",
            "Điều 67 về sửa đổi quy định xử phạt trong hàng không dân dụng bị bãi bỏ trước bởi Nghị định 17. Điều 66 liên quan trục xuất bị bãi bỏ sau bởi Nghị định 59.",
            [1088, 1089, 1090, 1091],
            [122],
            [225],
        ),
        (
            "Trong tháng 3/2026, giữa quy định sửa việc thi hành quyết định trục xuất và quy định sửa thẩm quyền công an trong xử phạt hàng không, nội dung nào đã bị bãi bỏ trước? Đối chiếu tiếp với thời điểm đầu tháng 4 và dẫn cả ba văn bản.",
            "Trong tháng 3, Điều 67 đã bị bãi bỏ còn Điều 66 chưa bị bãi bỏ theo hai mốc này. Từ 01/04/2026 Điều 66 cũng bị bãi bỏ.",
            [1089, 1090, 1091],
            [122],
            [225],
        ),
    )

    history(
        "179941",
        "thue",
        "187601",
        "187035",
        (
            "So sánh điểm h khoản 2 Điều 12 và khoản 6 Điều 4 Luật 67/2025/QH15 trước và sau hai sửa đổi lần lượt có hiệu lực tháng 3 và tháng 7/2026. Dẫn chiếu Luật Đầu tư và phạm vi thu nhập từ đào tạo nghề thay đổi ra sao?",
            "Dẫn chiếu chuyển từ khoản 2 Điều 20 sang khoản 2 Điều 17 Luật Đầu tư. Khoản 6 bổ sung hoạt động tổ chức lao động, hướng nghiệp, dạy nghề cho phạm nhân.",
            [114, 46],
            [491],
            [1330],
        ),
        (
            "Một doanh nghiệp vừa có dự án đầu tư thuộc diện hỗ trợ đặc biệt vừa tổ chức dạy nghề cho phạm nhân. Đối chiếu hai mốc thay đổi trong năm 2026 với luật thuế thu nhập doanh nghiệp ban đầu. Điều khoản nào thay đổi trước, và vào tháng 4 hoạt động dạy nghề này đã được ghi rõ trong khoản miễn thuế đó chưa?",
            "Điều khoản về dự án đầu tư thay đổi từ tháng 3. Tháng 4 khoản 6 chưa ghi hoạt động tổ chức dạy nghề cho phạm nhân. Nội dung này được bổ sung từ tháng 7.",
            [46, 114],
            [491],
            [1330],
        ),
    )
    history(
        "179347",
        "xu_phat_hanh_chinh",
        "185254",
        "87bedeb",
        (
            "Theo khoản 5 Điều 8 Nghị định 189/2025/NĐ-CP và hai lần sửa đổi, Trưởng phòng Hồ sơ nghiệp vụ ở Công an cấp tỉnh xuất hiện từ bản nào? Đối chiếu với Trưởng phòng Tham mưu tổng hợp thuộc Cục An ninh nội địa qua cả ba danh sách.",
            "Trong nhóm cấp tỉnh, Trưởng phòng Hồ sơ nghiệp vụ xuất hiện ở bản tháng 12/2025 và tiếp tục có tên ở bản tháng 9/2026. Nhóm thuộc Cục An ninh nội địa ghi Trưởng phòng Tham mưu tổng hợp trong hai bản đầu, không còn ghi chức danh này ở bản cuối.",
            [92],
            [1137],
            [8],
        ),
        (
            "Danh sách chức danh công an có thẩm quyền xử phạt thay đổi qua bản ban đầu năm 2025, tháng 12/2025 và tháng 9/2026 như thế nào đối với Trưởng phòng An ninh Công giáo, Trưởng phòng Hồ sơ nghiệp vụ cấp tỉnh và Trưởng Công an cửa khẩu cảng hàng không quốc tế?",
            "Trưởng phòng An ninh Công giáo và Trưởng Công an cửa khẩu cảng hàng không quốc tế có tên ở cả ba bản. Trưởng phòng Hồ sơ nghiệp vụ trong nhóm cấp tỉnh xuất hiện từ bản tháng 12/2025.",
            [92],
            [1137],
            [8],
        ),
    )
    history(
        "178549",
        "doanh_nghiep",
        "186541",
        "187566",
        (
            "Trong Thông tư 38/2025/TT-BCT, Điều 7 và khoản 6 Điều 1 lần lượt bị tác động thế nào trong tháng 1 và tháng 4/2026? Nêu nhiệm vụ cũ về thẩm định kế hoạch ở Điều 7 và đối chiếu nội dung khoản 6 trước và sau sửa đổi.",
            "Thông tư 01 bãi bỏ Điều 7, trong đó có nội dung thẩm định kế hoạch. Thông tư 15 sửa khoản 6 Điều 1 về nhiệm vụ cơ quan chuyên môn.",
            [47, 8],
            [104],
            [3, 4],
        ),
        (
            "Trong các quy định phân cấp của Bộ Công Thương ban hành giữa năm 2025, căn cứ về thẩm định kế hoạch phòng ngừa sự cố hóa chất và căn cứ về nhiệm vụ cơ quan chuyên môn trong xây dựng, phòng cháy có cùng bị bãi bỏ không? Nêu nội dung ban đầu và diễn biến đến tháng 4/2026.",
            "Điều 7 liên quan hóa chất bị bãi bỏ tháng 1. Với nhiệm vụ cơ quan chuyên môn, khoản 6 Điều 1 được sửa tháng 4. Hai nội dung chịu hai hình thức tác động khác nhau.",
            [8, 46, 47],
            [104],
            [3, 4],
        ),
    )
    history(
        "179108",
        "doanh_nghiep",
        "183655",
        "187276",
        (
            "Đối chiếu khoản 1 Điều 14 và khoản 2 Điều 16 Nghị định 165/2025/NĐ-CP qua các lần sửa đổi. Ai ban hành khung quản trị dữ liệu dùng chung ở mỗi giai đoạn và căn cứ bảo vệ dữ liệu quan trọng là dữ liệu cá nhân thay đổi thế nào?",
            "Thẩm quyền ban hành khung chuyển từ Bộ Công an sang Thủ tướng Chính phủ. Khoản 2 Điều 16 sau đó dẫn chiếu Luật Bảo vệ dữ liệu cá nhân và văn bản quy định chi tiết.",
            [120, 155],
            [128],
            [378],
        ),
        (
            "Một cơ quan kết nối cơ sở dữ liệu với Trung tâm dữ liệu quốc gia cần xây dựng khung quản lý chi tiết và xử lý dữ liệu cá nhân quan trọng xuyên biên giới. So sánh trách nhiệm xây dựng khung và căn cứ bảo vệ dữ liệu theo bản tháng 7/2025, lần sửa tháng 10 và lần sửa đầu 2026.",
            "Khung chi tiết của cơ quan quản lý cơ sở dữ liệu phải được xem cùng khung quốc gia thay đổi tháng 10. Từ đầu 2026 cần đối chiếu quy định mới về dữ liệu cá nhân và xử lý xuyên biên giới tại khoản 2 Điều 16.",
            [120, 121, 155],
            [128, 129],
            [378],
        ),
    )
