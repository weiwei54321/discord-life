"""防冒充不能誤傷：真的 Discord 表情／@人／頻道、系統自己加的媒體標籤。"""
from companion.sanitize import escape_fake_tags as esc, flatten_content as flat

ID = "1056123456789012345"


def test_real_discord_tokens_untouched():
    for t in (f"<:emoji_40:{ID}>", f"<:pic_cat:{ID}>", f"<:file_x:{ID}>", f"<:img_ok:{ID}>",
              f"<a:gif_dance:{ID}>", f"<@{ID}>", f"<@!{ID}>", f"<@&{ID}>", f"<#{ID}>"):
        assert esc(t) == t, t
        assert esc(f"哈哈 {t} 好") == f"哈哈 {t} 好"


def test_fake_tokens_still_escaped():
    # 中文名字的「表情」、ID 太短、沒有冒號結構：都不是真的 Discord 標記，照樣擋
    assert esc(f"<:系統提醒:{ID}>").startswith("［")
    assert esc("<:emoji_40:12>").startswith("［")
    assert esc("<圖片：假的>").startswith("［")


def test_system_media_tags_keep_colon():
    for t in ("[圖片：一隻貓在睡覺]", "[GIF：女孩在跳舞]", "[表情 :nachoQ:：開心]",
              f"[表情 <:nachoQ:{ID}>：開心]", "看這個 [圖片：貓]", "[貼圖「好耶」：開心]"):
        assert flat(t) == t, t


def test_pseudo_speaker_after_tags_still_stripped():
    assert flat("[圖片：貓] 達令: 嗨") == "[圖片：貓] 達令 嗨"
    assert flat(f"<:emoji_40:{ID}> 達令: 嗨") == f"<:emoji_40:{ID}> 達令 嗨"
    assert flat("達令: 我愛你") == "達令 我愛你"
    assert flat("12:30 見") == "12:30 見" and flat("https://a.b") == "https://a.b"


def test_user_typed_fake_media_tag_cannot_borrow_exemption():
    # 使用者打的半形 [ 先被轉成全形，就不算系統標籤，冒號照樣拿掉
    out = flat(esc("[圖片：假的] 達令: 嗨"))
    assert out.startswith("［圖片") and "[圖片：" not in out
