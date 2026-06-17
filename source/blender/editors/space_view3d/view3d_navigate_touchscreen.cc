/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spview3d
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_userdef_types.h"

#include "BLI_math_color.h"
#include "BLI_math_base.hh"
#include "BLI_rect.h"
#include "BLI_string.h"
#include "BLI_time.h"

#include "BLF_api.hh"

#include "BKE_context.hh"
#include "BKE_screen.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "ED_screen.hh"
#include "ED_space_api.hh"

#include "UI_interface_c.hh"
#include "UI_resources.hh"

#include "view3d_intern.hh"
#include "view3d_navigate.hh"

namespace blender {

namespace {

constexpr float TOUCHSCREEN_LENS_MIN = 15.0f;
constexpr float TOUCHSCREEN_LENS_MAX = 250.0f;
constexpr float TOUCHSCREEN_LENS_SENSITIVITY = 0.20f;
constexpr double TOUCHSCREEN_TOAST_HOLD_SECONDS = 2.0;
constexpr double TOUCHSCREEN_TOAST_FADE_SECONDS = 0.35;

struct TouchscreenToastData {
  ARegion *region = nullptr;
  ARegionType *region_type = nullptr;
  void *draw_handle = nullptr;
  char text[64] = "";
  double last_update_time = 0.0;
  bool active = false;
};

static TouchscreenToastData g_touchscreen_toast;

static bool event_is_touchscreen_three_finger_pan(const wmEvent *event)
{
  return event->type == MOUSEPAN && (event->flag & WM_EVENT_SOURCE_TOUCHSCREEN) &&
         (event->flag & WM_EVENT_MULTITOUCH_THREE_FINGERS);
}

static bool event_is_touchscreen_three_finger_tap(const wmEvent *event)
{
  return event->type == THREEFINGERTAP && (event->flag & WM_EVENT_SOURCE_TOUCHSCREEN) &&
         (event->flag & WM_EVENT_MULTITOUCH_THREE_FINGERS);
}

static float touchscreen_toast_alpha(const TouchscreenToastData *data)
{
  const double elapsed = BLI_time_now_seconds() - data->last_update_time;
  if (elapsed <= TOUCHSCREEN_TOAST_HOLD_SECONDS) {
    return 1.0f;
  }
  const double fade_elapsed = elapsed - TOUCHSCREEN_TOAST_HOLD_SECONDS;
  return float(1.0 - math::clamp(fade_elapsed / TOUCHSCREEN_TOAST_FADE_SECONDS, 0.0, 1.0));
}

static bool touchscreen_toast_expired(const TouchscreenToastData *data)
{
  return (BLI_time_now_seconds() - data->last_update_time) >
         (TOUCHSCREEN_TOAST_HOLD_SECONDS + TOUCHSCREEN_TOAST_FADE_SECONDS);
}

static void touchscreen_toast_draw(const bContext * /*C*/, ARegion *region, void *arg)
{
  TouchscreenToastData *data = static_cast<TouchscreenToastData *>(arg);
  if (!data->active || region != data->region) {
    return;
  }

  if (touchscreen_toast_expired(data)) {
    data->active = false;
    ED_region_tag_redraw(region);
    return;
  }

  const float alpha = touchscreen_toast_alpha(data);
  if (alpha <= 0.0f) {
    return;
  }

  const int font_id = BLF_default();
  BLF_size(font_id, 15.0f * UI_SCALE_FAC);
  BLF_enable(font_id, BLF_SHADOW);
  const float shadow_color[4] = {0.0f, 0.0f, 0.0f, 0.45f * alpha};
  BLF_shadow(font_id, FontShadowType::Outline, shadow_color);
  BLF_shadow_offset(font_id, 0, 0);

  float text_width = 0.0f;
  float text_height = 0.0f;
  const size_t text_len = std::strlen(data->text);
  BLF_width_and_height(font_id, data->text, text_len, &text_width, &text_height);

  const float pad_x = 38.0f * UI_SCALE_FAC;
  const float height = 34.0f * UI_SCALE_FAC;
  const float width = std::max(128.0f * UI_SCALE_FAC, text_width + pad_x * 2.0f);
  const float x = (region->winx - width) * 0.5f;
  const float y = region->winy - (70.0f * UI_SCALE_FAC);

  const bTheme *btheme = ui::theme::theme_get();
  const uiWidgetColors *wcol = &btheme->tui.wcol_tooltip;
  float background_color[4];
  float text_color[4];
  rgba_uchar_to_float(background_color, wcol->inner);
  rgba_uchar_to_float(text_color, wcol->text);
  background_color[3] *= alpha;
  text_color[3] *= alpha;

  rctf rect;
  rect.xmin = x;
  rect.xmax = x + width;
  rect.ymin = y;
  rect.ymax = y + height;
  ui::draw_roundbox_corner_set(ui::CNR_ALL);
  ui::draw_roundbox_4fv(&rect, true, height * 0.5f, background_color);

  BLF_color4fv(font_id, text_color);
  BLF_position(font_id, x + (width - text_width) * 0.5f, y + (height - text_height) * 0.5f, 0.0f);
  BLF_draw(font_id, data->text, text_len);
  BLF_disable(font_id, BLF_SHADOW);

  if (!touchscreen_toast_expired(data)) {
    ED_region_tag_redraw(region);
  }
}

static bool touchscreen_toast_ensure_callback(ARegion *region)
{
  if (region == nullptr || region->runtime == nullptr || region->runtime->type == nullptr) {
    return false;
  }

  ARegionType *region_type = region->runtime->type;
  if (g_touchscreen_toast.draw_handle != nullptr &&
      g_touchscreen_toast.region_type != region_type)
  {
    ED_region_draw_cb_exit(g_touchscreen_toast.region_type, g_touchscreen_toast.draw_handle);
    g_touchscreen_toast.draw_handle = nullptr;
    g_touchscreen_toast.region_type = nullptr;
  }

  if (g_touchscreen_toast.draw_handle == nullptr) {
    g_touchscreen_toast.draw_handle = ED_region_draw_cb_activate(
        region_type, touchscreen_toast_draw, &g_touchscreen_toast, REGION_DRAW_POST_PIXEL);
    g_touchscreen_toast.region_type = region_type;
  }

  return g_touchscreen_toast.draw_handle != nullptr;
}

static void touchscreen_toast_show(bContext *C, const char *text)
{
  ARegion *region = CTX_wm_region(C);
  if (!touchscreen_toast_ensure_callback(region)) {
    return;
  }

  g_touchscreen_toast.region = region;
  g_touchscreen_toast.active = true;
  STRNCPY(g_touchscreen_toast.text, text);
  g_touchscreen_toast.last_update_time = BLI_time_now_seconds();
  ED_region_tag_redraw(region);
}

static bool touchscreen_focal_apply_event(bContext *C, const wmEvent *event)
{
  if (!event_is_touchscreen_three_finger_pan(event)) {
    return false;
  }

  View3D *v3d = CTX_wm_view3d(C);
  ARegion *region = CTX_wm_region(C);
  RegionView3D *rv3d = region ? static_cast<RegionView3D *>(region->regiondata) : nullptr;
  if (v3d == nullptr || rv3d == nullptr || rv3d->persp != RV3D_PERSP) {
    return true;
  }

  const int delta_y = event->xy[1] - event->prev_xy[1];
  const float old_lens = v3d->lens;
  const float new_lens = math::clamp(old_lens - float(delta_y) * TOUCHSCREEN_LENS_SENSITIVITY,
                                     TOUCHSCREEN_LENS_MIN,
                                     TOUCHSCREEN_LENS_MAX);
  if (new_lens != old_lens) {
    v3d->lens = new_lens;
    if (old_lens > 0.0f) {
      rv3d->dist *= new_lens / old_lens;
    }
    ED_region_tag_redraw(region);
    WM_event_add_notifier(C, NC_SPACE | ND_SPACE_VIEW3D, v3d);
  }

  char text[64];
  std::snprintf(text, sizeof(text), "%d mm", int(std::round(new_lens)));
  touchscreen_toast_show(C, text);
  return true;
}

}  // namespace

static wmOperatorStatus touchscreen_focal_invoke(bContext *C, wmOperator * /*op*/, const wmEvent *event)
{
  if (!event_is_touchscreen_three_finger_pan(event)) {
    return OPERATOR_PASS_THROUGH;
  }

  View3D *v3d = CTX_wm_view3d(C);
  ARegion *region = CTX_wm_region(C);
  RegionView3D *rv3d = region ? static_cast<RegionView3D *>(region->regiondata) : nullptr;
  if (v3d == nullptr || rv3d == nullptr || rv3d->persp != RV3D_PERSP) {
    return OPERATOR_PASS_THROUGH;
  }

  touchscreen_focal_apply_event(C, event);
  return OPERATOR_FINISHED;
}

void VIEW3D_OT_touchscreen_focal_length(wmOperatorType *ot)
{
  ot->name = "Touchscreen Focal Length";
  ot->description = "Adjust viewport focal length with a three-finger touchscreen drag";
  ot->idname = "VIEW3D_OT_touchscreen_focal_length";

  ot->invoke = touchscreen_focal_invoke;
  ot->poll = ED_operator_rv3d_user_region_poll;

  ot->flag = 0;
}

static wmOperatorStatus touchscreen_persportho_invoke(bContext *C,
                                                      wmOperator * /*op*/,
                                                      const wmEvent *event)
{
  if (!event_is_touchscreen_three_finger_tap(event)) {
    return OPERATOR_PASS_THROUGH;
  }

  View3D *v3d = CTX_wm_view3d(C);
  ARegion *region = CTX_wm_region(C);
  RegionView3D *rv3d = region ? static_cast<RegionView3D *>(region->regiondata) : nullptr;
  if (v3d == nullptr || rv3d == nullptr || rv3d->persp == RV3D_CAMOB ||
      (RV3D_LOCK_FLAGS(rv3d) & RV3D_LOCK_ANY_TRANSFORM))
  {
    return OPERATOR_PASS_THROUGH;
  }

  ED_view3d_smooth_view_force_finish(C, v3d, region);

  const bool switch_to_perspective = rv3d->persp == RV3D_ORTHO;
  rv3d->persp = switch_to_perspective ? RV3D_PERSP : RV3D_ORTHO;
  rv3d->rflag &= ~RV3D_WAS_CAMOB;
  ED_region_tag_redraw(region);

  touchscreen_toast_show(C, switch_to_perspective ? "Perspective" : "Orthographic");
  return OPERATOR_FINISHED;
}

void VIEW3D_OT_touchscreen_persportho(wmOperatorType *ot)
{
  ot->name = "Touchscreen Perspective/Orthographic";
  ot->description = "Switch user perspective/orthographic view with a three-finger double tap";
  ot->idname = "VIEW3D_OT_touchscreen_persportho";

  ot->invoke = touchscreen_persportho_invoke;
  ot->poll = ED_operator_rv3d_user_region_poll;

  ot->flag = 0;
}

}  // namespace blender
