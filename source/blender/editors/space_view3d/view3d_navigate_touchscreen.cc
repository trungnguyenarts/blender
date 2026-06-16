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

#include "MEM_guardedalloc.h"

#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_userdef_types.h"

#include "BLI_math_base.hh"
#include "BLI_string.h"
#include "BLI_time.h"

#include "BLF_api.hh"

#include "GPU_immediate.hh"
#include "GPU_state.hh"

#include "BKE_context.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "ED_screen.hh"
#include "ED_space_api.hh"

#include "UI_interface_c.hh"

#include "view3d_intern.hh"

namespace blender {

namespace {

constexpr float TOUCHSCREEN_LENS_MIN = 15.0f;
constexpr float TOUCHSCREEN_LENS_MAX = 250.0f;
constexpr float TOUCHSCREEN_LENS_SENSITIVITY = 0.20f;
constexpr double TOUCHSCREEN_TOAST_HOLD_SECONDS = 2.0;
constexpr double TOUCHSCREEN_TOAST_FADE_SECONDS = 0.35;
constexpr double TOUCHSCREEN_TOAST_TIMER_STEP = 1.0 / 30.0;
constexpr float TOUCHSCREEN_PI = 3.14159265358979323846f;

struct TouchscreenToastData {
  ARegion *region = nullptr;
  ARegionType *region_type = nullptr;
  wmTimer *timer = nullptr;
  void *draw_handle = nullptr;
  char text[64] = "";
  double last_update_time = 0.0;
};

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

static void touchscreen_toast_draw_pill(const float x,
                                        const float y,
                                        const float width,
                                        const float height,
                                        const float alpha)
{
  const float radius = height * 0.5f;
  const int segments = 16;
  const float color[4] = {0.78f, 0.78f, 0.78f, 0.82f * alpha};

  GPU_blend(GPU_BLEND_ALPHA);
  immBindBuiltinProgram(GPU_SHADER_3D_UNIFORM_COLOR);
  uint pos = GPU_vertformat_attr_add(
      immVertexFormat(), "pos", GPU_COMP_F32, 2, GPU_FETCH_FLOAT);
  immUniformColor4fv(color);

  immBegin(GPU_PRIM_TRIS, 6 + segments * 6);

  immVertex2f(pos, x + radius, y);
  immVertex2f(pos, x + width - radius, y);
  immVertex2f(pos, x + width - radius, y + height);
  immVertex2f(pos, x + radius, y);
  immVertex2f(pos, x + width - radius, y + height);
  immVertex2f(pos, x + radius, y + height);

  for (int side = 0; side < 2; side++) {
    const float cx = side == 0 ? x + radius : x + width - radius;
    const float cy = y + radius;
    const float start = side == 0 ? TOUCHSCREEN_PI * 0.5f : -TOUCHSCREEN_PI * 0.5f;
    const float end = side == 0 ? TOUCHSCREEN_PI * 1.5f : TOUCHSCREEN_PI * 0.5f;
    for (int i = 0; i < segments; i++) {
      const float a0 = start + (end - start) * (float(i) / float(segments));
      const float a1 = start + (end - start) * (float(i + 1) / float(segments));
      immVertex2f(pos, cx, cy);
      immVertex2f(pos, cx + std::cos(a0) * radius, cy + std::sin(a0) * radius);
      immVertex2f(pos, cx + std::cos(a1) * radius, cy + std::sin(a1) * radius);
    }
  }

  immEnd();
  immUnbindProgram();
  GPU_blend(GPU_BLEND_NONE);
}

static void touchscreen_toast_draw(const bContext * /*C*/, ARegion *region, void *arg)
{
  TouchscreenToastData *data = static_cast<TouchscreenToastData *>(arg);
  if (region != data->region) {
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

  touchscreen_toast_draw_pill(x, y, width, height, alpha);

  BLF_color4f(font_id, 1.0f, 1.0f, 1.0f, alpha);
  BLF_position(font_id, x + (width - text_width) * 0.5f, y + (height - text_height) * 0.5f, 0.0f);
  BLF_draw(font_id, data->text, text_len);
  BLF_disable(font_id, BLF_SHADOW);
}

static void touchscreen_toast_free(bContext *C, TouchscreenToastData *data)
{
  if (data == nullptr) {
    return;
  }
  wmWindowManager *wm = CTX_wm_manager(C);
  if (wm && data->timer) {
    WM_event_timer_remove(wm, CTX_wm_window(C), data->timer);
  }
  if (data->draw_handle && data->region_type) {
    ED_region_draw_cb_exit(data->region_type, data->draw_handle);
  }
  MEM_delete(data);
}

static TouchscreenToastData *touchscreen_toast_create(bContext *C, const char *text)
{
  ARegion *region = CTX_wm_region(C);
  if (region == nullptr || region->runtime == nullptr || region->runtime->type == nullptr) {
    return nullptr;
  }

  TouchscreenToastData *data = MEM_new<TouchscreenToastData>(__func__);
  data->region = region;
  data->region_type = region->runtime->type;
  data->timer = WM_event_timer_add(
      CTX_wm_manager(C), CTX_wm_window(C), TIMER, TOUCHSCREEN_TOAST_TIMER_STEP);
  data->draw_handle = ED_region_draw_cb_activate(
      data->region_type, touchscreen_toast_draw, data, REGION_DRAW_POST_PIXEL);
  STRNCPY(data->text, text);
  data->last_update_time = BLI_time_now_seconds();
  ED_region_tag_redraw(region);
  return data;
}

static void touchscreen_toast_update(TouchscreenToastData *data, const char *text)
{
  STRNCPY(data->text, text);
  data->last_update_time = BLI_time_now_seconds();
  ED_region_tag_redraw(data->region);
}

static wmOperatorStatus touchscreen_toast_modal(bContext *C,
                                                wmOperator *op,
                                                const wmEvent *event,
                                                bool (*event_update_fn)(bContext *,
                                                                        wmOperator *,
                                                                        const wmEvent *))
{
  TouchscreenToastData *data = static_cast<TouchscreenToastData *>(op->customdata);
  if (data == nullptr) {
    return OPERATOR_CANCELLED;
  }

  if (event_update_fn && event_update_fn(C, op, event)) {
    return OPERATOR_RUNNING_MODAL;
  }

  if (event->type == TIMER && event->customdata == data->timer) {
    ED_region_tag_redraw(data->region);
    if (touchscreen_toast_expired(data)) {
      touchscreen_toast_free(C, data);
      op->customdata = nullptr;
      return OPERATOR_FINISHED | OPERATOR_PASS_THROUGH;
    }
    return OPERATOR_RUNNING_MODAL | OPERATOR_PASS_THROUGH;
  }

  return OPERATOR_RUNNING_MODAL | OPERATOR_PASS_THROUGH;
}

static bool touchscreen_focal_apply_event(bContext *C, wmOperator *op, const wmEvent *event)
{
  if (!event_is_touchscreen_three_finger_pan(event)) {
    return false;
  }

  TouchscreenToastData *data = static_cast<TouchscreenToastData *>(op->customdata);
  View3D *v3d = CTX_wm_view3d(C);
  RegionView3D *rv3d = data ? static_cast<RegionView3D *>(data->region->regiondata) : nullptr;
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
    ED_region_tag_redraw(data->region);
    WM_event_add_notifier(C, NC_SPACE | ND_SPACE_VIEW3D, v3d);
  }

  char text[64];
  std::snprintf(text, sizeof(text), "%d mm", int(std::round(new_lens)));
  touchscreen_toast_update(data, text);
  return true;
}

static wmOperatorStatus touchscreen_focal_modal(bContext *C, wmOperator *op, const wmEvent *event)
{
  return touchscreen_toast_modal(C, op, event, touchscreen_focal_apply_event);
}

static void touchscreen_toast_cancel(bContext *C, wmOperator *op)
{
  touchscreen_toast_free(C, static_cast<TouchscreenToastData *>(op->customdata));
  op->customdata = nullptr;
}

}  // namespace

static wmOperatorStatus touchscreen_focal_invoke(bContext *C, wmOperator *op, const wmEvent *event)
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

  char text[64];
  std::snprintf(text, sizeof(text), "%d mm", int(std::round(v3d->lens)));
  op->customdata = touchscreen_toast_create(C, text);
  if (op->customdata == nullptr) {
    return OPERATOR_CANCELLED;
  }

  touchscreen_focal_apply_event(C, op, event);
  WM_event_add_modal_handler(C, op);
  return OPERATOR_RUNNING_MODAL;
}

void VIEW3D_OT_touchscreen_focal_length(wmOperatorType *ot)
{
  ot->name = "Touchscreen Focal Length";
  ot->description = "Adjust viewport focal length with a three-finger touchscreen drag";
  ot->idname = "VIEW3D_OT_touchscreen_focal_length";

  ot->invoke = touchscreen_focal_invoke;
  ot->modal = touchscreen_focal_modal;
  ot->cancel = touchscreen_toast_cancel;
  ot->poll = ED_operator_rv3d_user_region_poll;

  ot->flag = OPTYPE_BLOCKING;
}

static wmOperatorStatus touchscreen_persportho_modal(bContext *C,
                                                     wmOperator *op,
                                                     const wmEvent *event)
{
  return touchscreen_toast_modal(C, op, event, nullptr);
}

static wmOperatorStatus touchscreen_persportho_invoke(bContext *C,
                                                      wmOperator *op,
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

  op->customdata = touchscreen_toast_create(C,
                                            switch_to_perspective ? "Perspective" : "Orthographic");
  if (op->customdata == nullptr) {
    return OPERATOR_FINISHED;
  }

  WM_event_add_modal_handler(C, op);
  return OPERATOR_RUNNING_MODAL;
}

void VIEW3D_OT_touchscreen_persportho(wmOperatorType *ot)
{
  ot->name = "Touchscreen Perspective/Orthographic";
  ot->description = "Switch user perspective/orthographic view with a three-finger double tap";
  ot->idname = "VIEW3D_OT_touchscreen_persportho";

  ot->invoke = touchscreen_persportho_invoke;
  ot->modal = touchscreen_persportho_modal;
  ot->cancel = touchscreen_toast_cancel;
  ot->poll = ED_operator_rv3d_user_region_poll;

  ot->flag = OPTYPE_BLOCKING;
}

}  // namespace blender
