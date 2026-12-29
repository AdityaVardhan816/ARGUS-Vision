import { Controller, Get, VERSION_NEUTRAL } from '@nestjs/common';
import { EventsService } from '@/events/events.service';

@Controller({ path: 'health', version: VERSION_NEUTRAL })
export class HealthController {
  constructor(private readonly eventsService: EventsService) {}

  @Get()
  getHealth() {
    return {
      status: 'ok',
      service: 'argus-control-plane-api',
      kafka_enabled: process.env.KAFKA_ENABLED === 'true',
      stats: this.eventsService.getStats(),
    };
  }
}
